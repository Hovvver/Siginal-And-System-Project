# from scipy.io import wavfile 
# """
# scipy.io 是 Python 科学计算库 SciPy 中的一个模块，主要用来读取和保存各种格式的数据文件。
# 我们可以把它拆开理解：
# - SciPy:Scientific Python,科学计算库,用于信号处理、数学计算、优化等。
# - io:Input / Output,输入与输出。
# - scipy.io:专门负责数据文件的读取与写入。

# scipy.io.loadmat()	读取 MATLAB 的 .mat 文件
# scipy.io.savemat()	保存数据为 MATLAB 的 .mat 文件
# scipy.io.wavfile.read()	读取 .wav 音频文件
# scipy.io.wavfile.write()	生成 .wav 音频文件
# """

# fs,data =wavfile.read("training.wav") #读取音频文件，并返回两个结果 
# """
# fs:采样率，单位是Hz data:音频数据。
# fs :采样频率 fs=16000Hz，表示每秒采样16000次。
# data:音频数据，通常是一个一维或二维的数组，表示采样值
# """

# N=len(data) #计算音频数据的长度，即采样点数 len()是python内置函数，返回对象的长度或元素个数。
# duration=N/fs #计算音频的时长，单位是秒。时长=采样点数/采样频率


# print("采样率:", fs, "Hz") #打印采样率
# print("采样点数:", N) #打印采样点数
# print("音频时长:", duration, "秒") #打印音频时长

# print("音频数据类型:", type(data)) #打印音频数据类型 type()检查变量类型
# print("音频数据形状:", data.shape) #打印音频数据形状 shape表示数组形状
# print("音频数据维度:", data.dtype) #打印音频数据维度 dtype表示数据的存储类型

# print("音频数据前10个采样点:", data[:10]) #打印音频数据前10个采样点  data[:10]是切片操作表示0-9索引的元素
# print("音频数据第一个采样点:", data[0]) #打印音频数据第一个采样点
# print("音频数据第16000个采样点:", data[16000]) #打印音频数据最后一个采样点

# import numpy as np #导入numpy库，并起别名为np，numpy是Python科学计算的基础包，提供了多维数组对象和各种操作函数。
# t=np.arange(N)/fs #生成时间序列，np.arange(N)生成0到N-1的整数数组，除以采样率fs得到时间序列，单位是秒。

# import matplotlib.pyplot as plt #导入matplotlib库中的pyplot模块，并起别名为plt，matplotlib是Python的绘图库，pyplot提供了类似MATLAB的绘图接口。
# plt.plot(t, data) #绘制音频波形图

#whole code
#import libraries
import numpy as np
import matplotlib.pyplot as plt
import scipy.io.wavfile as wavfile

#1.read audio file
fs,data=wavfile.read("training.wav") #读取音频文件，并返回两个结果


#2.calculate duration
N=len(data) #计算音频数据的长度，即采样点数
duration=N/fs #计算音频的时长，单位是秒。

print("Frequnecy:",fs,"Hz")
print("Numver of sample:",N)
print("Duration:",duration,"s")

#3.Create time coordinates
t=np.arange(N)/fs #建立时间坐标

#4.plot audio waveform
plt.figure(figsize=(10,4)) #设置图形大小
plt.plot(t,data) #开始图形绘画

#手动定位 plt.xlim(0.20,0.70) #只显示0.20到0.70秒的音频波形

plt.xlabel("Time [s]") #设置x轴标签
plt.ylabel("Amplitude") #设置y轴标签
plt.title("Audio Waveform") #设置标题
plt.grid(True) #显示网格,便于观察时间
plt.tight_layout() #自动调整图表的布局，防止重叠

plt.savefig("audio_waveform.png",dpi=300) #保存图形为png文件

plt.show() #显示图形

#5.进行幅度包络处理
amplitude_envelope=np.abs(data.astype(float)) #计算幅度包络，取音频数据的绝对值

window_size=int(0.02*fs)

kernel=np.ones(window_size)/window_size #创建一个长度为window_size的平均滤波器
envelope=np.convolve(amplitude_envelope,kernel,mode='same') #进行卷积运算，得到平滑的幅度包络

plt.figure(figsize=(10,4)) #设置图形大小
plt.plot(t,envelope) #绘制幅度包络图
plt.xlabel("Time [s]") #设置x轴标签
plt.ylabel("Amplitude") #设置y轴标签
plt.title("Audio Envelope") #设置标题
plt.grid(True) #显示网格
plt.tight_layout() #自动调整图表的布局，防止重叠
plt.savefig("audio_envelope.png",dpi=300) #保存图形为png文件
plt.show() #显示图形

#6.检测音频区域
threshold=0.15*np.max(envelope) #设置阈值

active=envelope>threshold #检测音频区域，返回布尔数组
active_int=active.astype(int) #转化为整数,方便进行计算

changes =np.diff(np.concatenate(([0],active_int,[0]))) #concatenate用于进行拼接来防止首尾数据丢失,diff进行差分运算
#其中差分出结果1代表一次开始 -1代表一次结束
starts=np.where(changes==1)[0]
ends=np.where(changes==-1)[0]

#设置最小区间
min_length=int(0.1*fs) #设置最小区间长度为0.1秒
margin=int(0.05*fs) #设置边缘舍弃区

print("\nDetected audio segments:")

#构建DTMF表
low_std=[697,770,852,941]
high_std=[1209,1336,1477,1633]

#DTMF频率对应的数字
dtmf_map={
    (697,1209):'1',
    (697,1336):'2',
    (697,1477):'3',
    (770,1209):'4',
    (770,1336):'5',
    (770,1477):'6',
    (852,1209):'7',
    (852,1336):'8',
    (852,1477):'9',
    (941,1336):'0',
}
digits=[] #存储检测到的数字


count=0
for start,end in zip(starts,ends):
    if end-start<min_length: #如果音频区间小于最小区间，则舍弃
        continue

    count+=1
    segment=data[start+margin:end-margin] #获取音频区间，舍弃边缘部分
    N_seg=len(segment) #获取音频区间的采样点数
    window=np.hanning(N_seg) #创建汉宁窗，减少频谱泄漏
    segment_windowed=segment*window #对音频区间进行加窗


    spectrum=np.fft.rfft(segment_windowed) #进行快速傅里叶变换，得到频谱
    magnitude=np.abs(spectrum) #计算频谱的幅值
    freqs=np.fft.rfftfreq(N_seg,1/fs) #计算频率坐标，rfftfreq用于计算实数输入的FFT频率

    #进行分段频域搜索
    low_mask=(freqs>=650) & (freqs<=1000)
    high_mask=(freqs>=1150) & (freqs<=1550) 

    low_freqs=freqs[low_mask]
    low_magnitude=magnitude[low_mask]

    high_freqs=freqs[high_mask]
    high_magnitude=magnitude[high_mask]

    #找最大峰
    low_index=np.argmax(low_magnitude)
    high_index=np.argmax(high_magnitude)

    print(f"Segment:{count},Low freq:{low_freqs[low_index]:.2f}Hz,High freq:{high_freqs[high_index]:.2f}Hz")

    #根据频率查找对应的数字
    Low_standard=int(low_std[np.argmin(np.abs(low_std-low_freqs[low_index] ))])
    high_standard=int(high_std[np.argmin(np.abs(high_std-high_freqs[high_index] ))])

    digit=dtmf_map.get((Low_standard,high_standard),None)
    if digit is not None:
        digits.append(digit)
        print(f"Segment {count}: Detected digit: {digit}")

    plt.figure(figsize=(10,4)) #设置图形大小
    plt.plot(freqs,magnitude) #绘制频谱图
    plt.xlabel("Frequency [Hz]") #设置x轴标签
    plt.ylabel("Magnitude") #设置y轴标签
    plt.title(f"Audio Spectrum {count}") #设置标题
    plt.xlim(600,1600) #设置x轴范围
    plt.grid(True) #显示网格
    plt.tight_layout() #自动调整图表的布局，防止重叠
    plt.savefig(f"audio_spectrum_{count}.png",dpi=300) #保存图形为png文件
    plt.show() #显示图形
    print(f"Segment {count}: Start={start/fs:.3f}s, End={end/fs:.3f}s, Duration={(end-start)/fs:.3f}s")

#拼接字符
message=''.join(digits)
print(f"\nDetected message: {message}")
"""
#7.获取稳态结果
start =starts[0]
end =ends[0]

margin=int(0.05*fs) #设置边缘舍弃区
steady_state=data[start+margin:end-margin] #获取稳态结果，舍弃边缘部分

print(f"Start:{(start+margin)/fs:.3f}s, End:{(end-margin)/fs:.3f}s, Number of samples:{len(steady_state)}") #打印稳态结果的起始时间、结束时间和采样点数

#8.进行FFT分析
N_seg=len(steady_state) #获取稳态结果的采样点数

window=np.hanning(N_seg) #创建汉宁窗，减少频谱泄漏
segment_windowed=steady_state*window #对稳态结果进行加窗处理

spectrum=np.fft.rfft(segment_windowed) #进行快速傅里叶变换，得到频谱
freqs=np.fft.rfftfreq(N_seg,1/fs) #计算频率坐标，rfftfreq用于计算实数输入的FFT频率

plt.figure(figsize=(10,4)) #设置图形大小
plt.plot(freqs,np.abs(spectrum)) #绘制频谱图
plt.xlabel("Frequency [Hz]") #设置x轴标签
plt.ylabel("Magnitude") #设置y轴标签
plt.title("Audio Spectrum") #设置标题
plt.xlim(600,1600) #设置x轴范围为0到采样率的一半
plt.grid(True) #显示网格
plt.tight_layout() #自动调整图表的布局，防止重叠
plt.savefig("audio_spectrum.png",dpi=300) #保存图形为png文件
plt.show() #显示图形
"""

# 7. Training A4: Compare two FFT window lengths

start = starts[0]
end = ends[0]

plt.figure(figsize=(10, 4))

for margin_time in [0.18, 0.10]:

    # Convert margin time into samples
    margin = int(margin_time * fs)

    # Extract real audio samples
    segment = data[start+margin:end-margin]

    N_seg = len(segment)
    T_seg = N_seg / fs

    # Hann window and FFT
    window = np.hanning(N_seg)
    spectrum = np.abs(
        np.fft.rfft(segment * window)
    )
    freqs = np.fft.rfftfreq(N_seg, d=1/fs)

    # Find low-frequency peak
    low_mask = (freqs >= 650) & (freqs <= 1000)
    low_freqs = freqs[low_mask]
    low_mag = spectrum[low_mask]
    low_peak = low_freqs[np.argmax(low_mag)]

    # Find high-frequency peak
    high_mask = (freqs >= 1150) & (freqs <= 1550)
    high_freqs = freqs[high_mask]
    high_mag = spectrum[high_mask]
    high_peak = high_freqs[np.argmax(high_mag)]

    print(f"\nWindow length: {T_seg:.3f} s")
    print(f"FFT spacing: {fs/N_seg:.2f} Hz")
    print(f"Low peak: {low_peak:.2f} Hz")
    print(f"High peak: {high_peak:.2f} Hz")

    # Normalize for comparing peak shapes
    normalized = spectrum / np.max(low_mag)

    plt.plot(
        freqs,
        normalized,
        label=f"T = {T_seg:.2f} s"
    )

# Compare shapes around the 697 Hz peak
plt.xlim(620, 770)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Relative magnitude")
plt.title("Training A4 - Window Length Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("training_A4_comparison.png", dpi=300)
plt.show()
