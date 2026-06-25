/**
 * franka_server.cpp
 *
 * Standalone C++ server for Franka FR3 teleoperation via ZMQ and Protobuf.
 *
 * Startup sequence:
 *   1. Connect to robot, configure collision behavior and joint impedance.
 *   2. Move to home position using MotionGenerator (smooth trapezoidal trajectory).
 *   3. Enter teleoperation control loop:
 *      - Subscribes to LeaderCommand (ZMQ SUB) for target joint positions.
 *      - Applies command interpolation (rate limiter) to smooth sudden position jumps.
 *      - Computes joint impedance torques + coriolis feedforward.
 *      - Publishes FollowerState (ZMQ PUB): positions, velocities, ext. torques, EE pose.
 *      - Reverts to holding last position if commands time out.
 */

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>

#include <franka/exception.h>
#include <franka/model.h>
#include <franka/rate_limiting.h>
#include <franka/robot.h>
#include <zmq.hpp>

#include "examples_common.h"
#include "teleop.pb.h"

using namespace factr_teleop;

const char *mode_to_string(LeaderCommand::ControlMode mode)
{
    switch (mode)
    {
    case LeaderCommand::MODE_UNSPECIFIED:
        return "MODE_UNSPECIFIED";
    case LeaderCommand::MODE_TELEOP:
        return "MODE_TELEOP";
    case LeaderCommand::MODE_INFERENCE:
        return "MODE_INFERENCE";
    default:
        return "MODE_UNKNOWN";
    }
}

// ─── Constants ───────────────────────────────────────────────────────────────

// Per-joint stiffness and damping — matching the libfranka joint_impedance_control example.
// Wrist joints (5-7) are much lighter, so gains drop off to keep compliance natural.
// const std::array<double, 7> K_GAINS = {600.0, 600.0, 600.0, 600.0, 250.0, 150.0,  50.0};
// const std::array<double, 7> D_GAINS = { 50.0,  50.0,  50.0,  50.0,  30.0,  25.0,  15.0};

constexpr std::array<double, 7> K_GAINS = {120, 120, 120, 120, 45, 28, 12};
constexpr std::array<double, 7> D_GAINS =  {10, 10, 10, 10, 8, 7, 5};


// constexpr std::array<double, 7> K_GAINS = {60.0, 60.0, 60.0, 60.0, 25.0, 15.0, 5.0};
// constexpr std::array<double, 7> D_GAINS = {5.0, 5.0, 5.0, 5.0, 3.0, 2.5, 1.5};

constexpr double CMD_TIMEOUT_SECONDS = 0.5;

// EMA filter coefficient α for the command trajectory smoother.
// q_filtered(t) = α·q_cmd(t) + (1-α)·q_filtered(t-1)
//
// At 1 kHz control rate:
//   α = 0.001  →  time constant τ ≈ 1/α · 1ms = 1.0 s   (very slow / safe)
//   α = 0.005  →  τ ≈ 0.2 s   (moderate, good default for teleoperation)
//   α = 0.01   →  τ ≈ 0.1 s   (fast but still smooth)
//
// This replaces the hard per-cycle clamp and prevents Cartesian velocity spikes
// regardless of how large an incoming ZMQ command jump is.
constexpr double EMA_ALPHA = 0.01;

// Franka "ready" home pose (radians)
const std::array<double, 7> HOME_Q = {
    0.0, -M_PI / 4.0, 0.0, -3.0 * M_PI / 4.0, 0.0, M_PI / 2.0, M_PI / 4.0};

// ─── Global State ─────────────────────────────────────────────────────────────

std::atomic<bool> g_running{true};
void signal_handler(int)
{
    g_running = false;
    std::cout << "\n[Franka] Interrupt received, shutting down gracefully..." << std::endl;
}

struct SharedData
{
    std::mutex mutex;
    std::array<double, 7> teleop_q{};
    std::chrono::steady_clock::time_point teleop_time;
    LeaderCommand::ControlMode teleop_mode = LeaderCommand::MODE_UNSPECIFIED;
    bool has_teleop = false;

    std::array<double, 7> inference_q{};
    std::chrono::steady_clock::time_point inference_time;
    LeaderCommand::ControlMode inference_mode = LeaderCommand::MODE_UNSPECIFIED;
    bool has_inference = false;
};

// ─── Main ─────────────────────────────────────────────────────────────────────

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cerr << "Usage: " << argv[0]
                  << " <robot-ip> [factr-ip] [cmd-port] [state-port] [inference-port]"
                  << std::endl;
        return -1;
    }

    std::string robot_ip = argv[1];
    std::string factr_ip = (argc > 2) ? argv[2] : "127.0.0.1";
    std::string cmd_port = (argc > 3) ? argv[3] : "5555";
    std::string state_port = (argc > 4) ? argv[4] : "5556";
    std::string inference_port = (argc > 5) ? argv[5] : "5561";

    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    SharedData shared_data;

    // ─── ZMQ Setup ────────────────────────────────────────────────────────────

    zmq::context_t context(1);

    // SUB: receives teleop LeaderCommand published by FACTR PC
    zmq::socket_t teleop_sub_socket(context, zmq::socket_type::sub);
    teleop_sub_socket.set(zmq::sockopt::conflate, 1);
    std::string teleop_sub_addr = "tcp://" + factr_ip + ":" + cmd_port;
    try
    {
        teleop_sub_socket.connect(teleop_sub_addr);
        teleop_sub_socket.set(zmq::sockopt::subscribe, "");
        std::cout << "[ZMQ] TELEOP SUB connected to " << teleop_sub_addr << std::endl;
    }
    catch (const zmq::error_t &e)
    {
        std::cerr << "[ZMQ] Failed to connect TELEOP SUB: " << e.what() << std::endl;
        return -1;
    }

    // SUB: receives inference LeaderCommand published by policy process
    zmq::socket_t inference_sub_socket(context, zmq::socket_type::sub);
    inference_sub_socket.set(zmq::sockopt::conflate, 1);
    std::string inference_sub_addr = "tcp://" + factr_ip + ":" + inference_port;
    try
    {
        inference_sub_socket.connect(inference_sub_addr);
        inference_sub_socket.set(zmq::sockopt::subscribe, "");
        std::cout << "[ZMQ] INFERENCE SUB connected to " << inference_sub_addr << std::endl;
    }
    catch (const zmq::error_t &e)
    {
        std::cerr << "[ZMQ] Failed to connect INFERENCE SUB: " << e.what() << std::endl;
        return -1;
    }

    // PUB: publishes FollowerState; FACTR PC and recorders subscribe
    zmq::socket_t pub_socket(context, zmq::socket_type::pub);
    pub_socket.set(zmq::sockopt::conflate, 1);
    std::string pub_addr = "tcp://*:" + state_port;
    try
    {
        pub_socket.bind(pub_addr);
        std::cout << "[ZMQ] PUB bound to " << pub_addr << std::endl;
    }
    catch (const zmq::error_t &e)
    {
        std::cerr << "[ZMQ] Failed to bind PUB: " << e.what() << std::endl;
        return -1;
    }

    // ─── Networking Thread ────────────────────────────────────────────────────

    // Wake up every 100 ms to check g_running, so Ctrl+C is never ignored.
    teleop_sub_socket.set(zmq::sockopt::rcvtimeo, 100);
    inference_sub_socket.set(zmq::sockopt::rcvtimeo, 100);

    std::thread network_thread([&]()
                               {
        LeaderCommand proto_cmd;
        uint64_t teleop_count = 0;
        uint64_t inference_count = 0;
        std::array<double, 7> last_q{};
        std::string last_source = "none";
        bool has_last_q = false;
        auto last_print = std::chrono::steady_clock::now();

        while (g_running) {
            try {
                zmq::message_t teleop_msg;
                auto teleop_res = teleop_sub_socket.recv(teleop_msg, zmq::recv_flags::dontwait);
                if (teleop_res && proto_cmd.ParseFromArray(teleop_msg.data(), teleop_msg.size()) &&
                    proto_cmd.joint_positions_size() == 7) {
                    std::array<double, 7> q_in;
                    for (int i = 0; i < 7; ++i) {
                        q_in[i] = proto_cmd.joint_positions(i);
                    }
                    {
                        std::lock_guard<std::mutex> lock(shared_data.mutex);
                        shared_data.teleop_q = q_in;
                        shared_data.teleop_time = std::chrono::steady_clock::now();
                        shared_data.teleop_mode = proto_cmd.control_mode();
                        shared_data.has_teleop = true;
                    }
                    ++teleop_count;
                    last_q = q_in;
                    last_source = "teleop";
                    has_last_q = true;
                }

                zmq::message_t inference_msg;
                auto inference_res =
                    inference_sub_socket.recv(inference_msg, zmq::recv_flags::dontwait);
                if (inference_res &&
                    proto_cmd.ParseFromArray(inference_msg.data(), inference_msg.size()) &&
                    proto_cmd.joint_positions_size() == 7) {
                    std::array<double, 7> q_in;
                    for (int i = 0; i < 7; ++i) {
                        q_in[i] = proto_cmd.joint_positions(i);
                    }
                    {
                        std::lock_guard<std::mutex> lock(shared_data.mutex);
                        shared_data.inference_q = q_in;
                        shared_data.inference_time = std::chrono::steady_clock::now();
                        shared_data.inference_mode = proto_cmd.control_mode();
                        shared_data.has_inference = true;
                    }
                    ++inference_count;
                    last_q = q_in;
                    last_source = "inference";
                    has_last_q = true;
                }

                auto now = std::chrono::steady_clock::now();
                double elapsed = std::chrono::duration<double>(now - last_print).count();
                if (elapsed >= 0.5 && has_last_q) {
                    std::cout << "[ZMQ] rx teleop=" << teleop_count
                              << " inference=" << inference_count
                              << " last=" << last_source << " q=[";
                    for (int i = 0; i < 7; ++i) {
                        std::cout << std::fixed << std::setprecision(3) << last_q[i];
                        if (i < 6) std::cout << ", ";
                    }
                    std::cout << "]" << std::endl;
                    last_print = now;
                }

                if (!teleop_res && !inference_res) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            } catch (const zmq::error_t&) {
                // Socket was closed during shutdown — exit cleanly.
                break;
            }
        } });

    // ─── Robot Control ────────────────────────────────────────────────────────

    try
    {
        std::cout << "[Franka] Connecting to " << robot_ip << "..." << std::endl;
        franka::Robot robot(robot_ip);

        // robot.setCollisionBehavior(
        //     {{20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0}},
        //     {{20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0}},
        //     {{10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0}},
        //     {{10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0}},
        //     {{20.0, 20.0, 20.0, 20.0, 20.0, 20.0}},
        //     {{20.0, 20.0, 20.0, 20.0, 20.0, 20.0}},
        //     {{10.0, 10.0, 10.0, 10.0, 10.0, 10.0}},
        //     {{10.0, 10.0, 10.0, 10.0, 10.0, 10.0}});

        robot.setCollisionBehavior({{100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                                   {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                                   {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                                   {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0}});

        robot.setJointImpedance({{3000, 3000, 3000, 2500, 2500, 2000, 2000}});
        // robot.setJointImpedance({{300.0, 300.0, 300.0, 250.0, 250.0, 200.0, 200.0}});

        franka::Model model = robot.loadModel();

        // ── Phase 1: Move to home position ───────────────────────────────────
        std::cout << "[Franka] Moving to home position..." << std::endl;
        MotionGenerator move_to_home(0.3, HOME_Q);
        robot.control(move_to_home);
        std::cout << "[Franka] Home reached. Starting teleoperation." << std::endl;
        robot.setJointImpedance({{.0, .0, .0, .0, .0, .0, .0}});
        
        if (!g_running)
        {
            goto cleanup;
        }

        // ── Phase 2: Teleoperation impedance control loop ─────────────────────
        {
            // q_filtered is the EMA-smoothed command trajectory.
            // Initialised from state.q on the first tick → zero error, zero torque.
            std::array<double, 7> q_filtered{};
            std::array<double, 7> q_hold{};
            bool hold_initialized = false;
            LeaderCommand::ControlMode active_mode = LeaderCommand::MODE_UNSPECIFIED;
            bool initialized = false;

            auto control_callback = [&](const franka::RobotState &state,
                                        franka::Duration /*period*/) -> franka::Torques
            {
                // Seed filter from actual robot position on the very first tick.
                if (!initialized)
                {
                    q_filtered = state.q;
                    initialized = true;
                }

                // 1. Read latest desired joint positions from ZMQ thread
                std::array<double, 7> q_desired = q_filtered; // default: hold
                {
                    std::lock_guard<std::mutex> lock(shared_data.mutex);
                    auto now = std::chrono::steady_clock::now();

                    bool teleop_fresh = false;
                    bool inference_fresh = false;
                    if (shared_data.has_teleop) {
                        double age = std::chrono::duration<double>(
                                         now - shared_data.teleop_time)
                                         .count();
                        teleop_fresh = age < CMD_TIMEOUT_SECONDS;
                    }
                    if (shared_data.has_inference) {
                        double age = std::chrono::duration<double>(
                                         now - shared_data.inference_time)
                                         .count();
                        inference_fresh = age < CMD_TIMEOUT_SECONDS;
                    }

                    LeaderCommand::ControlMode requested_mode = LeaderCommand::MODE_UNSPECIFIED;
                    if (teleop_fresh && shared_data.teleop_mode == LeaderCommand::MODE_TELEOP) {
                        requested_mode = LeaderCommand::MODE_TELEOP;
                        q_desired = shared_data.teleop_q;
                    } else if (inference_fresh &&
                               shared_data.inference_mode == LeaderCommand::MODE_INFERENCE) {
                        requested_mode = LeaderCommand::MODE_INFERENCE;
                        q_desired = shared_data.inference_q;
                    } else {
                        requested_mode = LeaderCommand::MODE_UNSPECIFIED;
                    }

                    if (requested_mode != active_mode)
                    {
                        active_mode = requested_mode;
                        std::cout << "[CTRL] mode -> " << mode_to_string(active_mode)
                                  << " (teleop_fresh=" << teleop_fresh
                                  << ", inference_fresh=" << inference_fresh << ")"
                                  << std::endl;
                        if (active_mode == LeaderCommand::MODE_UNSPECIFIED)
                        {
                            q_hold = state.q;
                            hold_initialized = true;
                        }
                    }

                    if (active_mode == LeaderCommand::MODE_UNSPECIFIED)
                    {
                        if (!hold_initialized)
                        {
                            q_hold = state.q;
                            hold_initialized = true;
                        }
                        q_desired = q_hold;
                    }
                }

                // 2. EMA filter: smooth any sudden command jump exponentially.
                //    q_filtered = α·q_desired + (1-α)·q_filtered
                //    No matter how large the jump, the velocity ramps up gradually,
                //    preventing Cartesian velocity spikes and "cartesian_reflex".
                for (int i = 0; i < 7; ++i)
                {
                    q_filtered[i] = EMA_ALPHA * q_desired[i] + (1.0 - EMA_ALPHA) * q_filtered[i];
                }

                // 3. Coriolis feedforward
                std::array<double, 7> coriolis = model.coriolis(state);

                // 4. Joint impedance control law with coriolis compensation
                std::array<double, 7> tau_d;
                for (int i = 0; i < 7; ++i)
                {
                    tau_d[i] = K_GAINS[i] * (q_filtered[i] - state.q[i]) - D_GAINS[i] * state.dq[i] + coriolis[i];
                }

                // 5. Torque rate limiter — respects hardware per-joint torque-rate limits.
                //    This is the same step used in the libfranka joint_impedance_control example.
                tau_d = franka::limitRate(franka::kMaxTorqueRate, tau_d, state.tau_J_d);

                // 5. Publish FollowerState to FACTR PC
                FollowerState proto_state;
                for (int i = 0; i < 7; ++i)
                {
                    proto_state.add_tau_ext(state.tau_ext_hat_filtered[i]);
                    proto_state.add_joint_positions(state.q[i]);
                    proto_state.add_joint_velocities(state.dq[i]);
                }
                for (int i = 0; i < 16; ++i)
                {
                    proto_state.add_ee_pose(state.O_T_EE[i]);
                }
                proto_state.set_timestamp_us(
                    std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count());

                std::string serialized;
                proto_state.SerializeToString(&serialized);
                zmq::message_t zmq_msg(serialized.data(), serialized.size());
                pub_socket.send(zmq_msg, zmq::send_flags::dontwait);

                if (!g_running)
                {
                    // Finish the control loop safely: hold position with gravity+coriolis
                    // compensation so the robot doesn't drop under its own weight.
                    std::array<double, 7> gravity = model.gravity(state);
                    std::array<double, 7> tau_safe;
                    for (int i = 0; i < 7; ++i)
                    {
                        tau_safe[i] = coriolis[i] + gravity[i];
                    }
                    return franka::MotionFinished(franka::Torques(tau_safe));
                }

                return tau_d;
            };

            robot.control(control_callback);
            std::cout << "[Franka] Control loop exited." << std::endl;
        }
    }
    catch (const franka::Exception &e)
    {
        std::cerr << "[Franka] Error: " << e.what() << std::endl;
    }

cleanup:
    g_running = false;
    // Close the SUB sockets first so the network thread's recv() unblocks immediately.
    teleop_sub_socket.close();
    inference_sub_socket.close();
    if (network_thread.joinable())
    {
        network_thread.join();
    }
    std::cout << "[Franka] Shutdown complete." << std::endl;
    return 0;
}
