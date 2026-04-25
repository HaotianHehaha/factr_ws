import os, yaml
import sys
import threading
import subprocess
import signal

from NetFT import Sensor as ATI
from data_collection_final.FT_base.FT_base import FTBase
import glog as log
import time, copy
import numpy as np
import pdb



class AtiFt(FTBase):
    def __init__(self, config):
        super().__init__(config)
        self._ip = config["ip"]
        self._start_times = config.get("test_times", 3000)
        self._ati = ATI(self._ip)
        self._mean = np.zeros(6)
        self._is_initialized = self.initialize()
        
    def initialize(self):
        if self._is_initialized:
            return True
        
        self.update_bias()
        log.info(f'ATI ft data {self._ip} successfully initialized!!!')
        return True
    
    def update_bias(self):
        self._ati.stopStreaming()
        self._mean = np.zeros(6)
        self._ati.zero()
        for i in range(self._start_times):
            self._mean += np.array(self._ati.getMeasurement())
        self._mean /= self._start_times
        log.info(f'new mean value for the ft: {self._mean}')
        self._ati.startStreaming()
    
    def get_ft_data(self):
        if not self._is_initialized:
            return None
        
        ft_data = self._ati.measurement()
        self._time_stamp = time.perf_counter()
        ft_data = np.array(ft_data) - self._mean
        ft_data /= 1e6
        ft_data[:3] = np.round(ft_data[:3], 2)
        ft_data[3:] = np.round(ft_data[3:], 3)
        return copy.deepcopy(ft_data), copy.deepcopy(self._time_stamp)
        
    def close(self):
        self._ati.stopStreaming()


class HighPriorityFTSampler:
    """高优先级力传感器采样器"""
    
    def __init__(self, ati_config,  sampling_interval=0.01):
        self.ati = AtiFt(ati_config)
        self.sampling_interval = sampling_interval
        self.ft_data_dict = {}
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.thread = None
        self.init_time = None
        self.sample_count = 0
        self.buffer_size = 300  # 最大缓存大小
        
    def _sampling_loop(self):
        """力传感器采样循环 - 独立运行，不受其他线程影响"""
        self.init_time = time.perf_counter()
        next_sample_time = self.init_time
        
        log.info("High priority FT sampling started")
        
        # 设置较高的线程优先级
        try:
            import os
            os.nice(-10)  # 提高优先级（需要权限）
        except:
            pass
        
        while not self.stop_event.is_set():
            current_time = time.perf_counter()
            
            # 如果已经错过了采样时间，立即采样
            if current_time >= next_sample_time:
                try:
                    ft_data, time_stamp = self.ati.get_ft_data()

                    if ft_data is not None:
                        relative_time = round(time_stamp - self.init_time, 4)
                        
                        # 使用原子操作更新数据
                        with self.lock:
                            self.ft_data_dict[str(relative_time)] = ft_data.copy().tolist()
                            if len(self.ft_data_dict) > self.buffer_size:
                                # 删除最旧的数据以保持缓存大小
                                oldest_key = list(self.ft_data_dict.keys())[0]
                                del self.ft_data_dict[oldest_key]
                            self.sample_count += 1
                            
                except Exception as e:
                    log.error(f"Error reading FT data: {e}")
                
                # 计算下一个采样时间点
                next_sample_time += self.sampling_interval
            else:
                # 短暂睡眠，避免过度占用CPU，但保持高频率检查
                time.sleep(0.0001)  # 100微秒
        
        # log.info(f"FT sampling stopped. Collected {self.sample_count} samples")
    
    def start(self):
        """启动采样"""
        if self.thread is None or not self.thread.is_alive():
            self.stop_event.clear()
            self.ft_data_dict.clear()
            self.sample_count = 0
            
            self.thread = threading.Thread(
                target=self._sampling_loop,
                name="FT_Sampler",
                daemon=False
            )
            self.thread.start()
            
            # 等待采样线程稳定启动
            time.sleep(0.1)
            log.info("FT sampler started")
    
    def stop(self, timeout=5.0):
        """停止采样"""
        if self.thread and self.thread.is_alive():
            self.stop_event.set()
            self.thread.join(timeout=timeout)
            
            if self.thread.is_alive():
                log.warning("FT sampling thread did not stop gracefully")
            else:
                log.info("FT sampling stopped successfully")
    
    def get_data(self):
        """获取采样数据"""
        with self.lock:
            return copy.deepcopy(self.ft_data_dict)
    
    def get_sample_count(self):
        """获取采样计数"""
        with self.lock:
            return self.sample_count
    
    def clear_buffer(self):
        """清除采样数据"""
        with self.lock:
            self.ft_data_dict.clear()
            self.sample_count = 0
