import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import find_peaks

def run_b1(fs,data):

    #read audio file
    #fs, data = wavfile.read("practice.wav") 将B1改为一个函数,fs和data数据通过main进行传递

    N = len(data)  # calculate the number of samples
    duration = N / fs  # calculate the duration in seconds

    print("Frequency:", fs, "Hz")
    print("Number of samples:", N)
    print("Duration:", duration, "s")

    x=data.astype(np.float32)  # convert data to float32 for processing
    t = np.arange(N) / fs  # create time array for plotting

    #Plot audio waveform
    plt.figure(figsize=(10, 4))
    plt.plot(t, x)

    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.title("Audio Waveform")
    plt.grid(True)
    plt.tight_layout()  # adjust layout to prevent overlap

    plt.savefig("practice_waveform.png", dpi=300)  # save the figure as a PNG file
    plt.show()  # display the plot

    ###Whole FFT 对整个音频进行FFT操作进行分析
    window = np.hanning(N)  # create a Hanning window
    x_windowed = x * window  # apply the window to the audio data
    spectrum = np.abs(np.fft.rfft(x_windowed))  # compute the FFT and take the magnitude
    freqs = np.fft.rfftfreq(N, 1/fs)  # compute the frequency bins,横坐标,单位长度为fs/N

    normalized_spectrum = spectrum / np.max(spectrum)  # 纵坐标,进行归一化,方便后续寻找局部最大峰值并进行滤波

    plt.figure(figsize=(10, 4))
    plt.plot(freqs, normalized_spectrum)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Normalized Magnitude")
    plt.title("Frequency Spectrum")

    plt.xlim(0, fs/2)  # limit x-axis to half the sampling frequency
    plt.grid(True)
    plt.tight_layout()  # adjust layout to prevent overlap

    plt.savefig("practice_spectrum.png", dpi=300)  # save the figure as a PNG file
    plt.show()  # display the plot
    """
    分析后确定算法:
    1.从 FFT 频谱中检测多个峰值
    2.尝试峰值配对(f_m=(f_2-f_1)/2)只保留接近合法 DTMF 频率的配对
    3.计算每组候选载波频率,即中点
    (f_c=(f_1+f_2)/2)
    4.统计载波候选值的聚集程度
    以此可以找出最可能的载波频率,以及我们想要的频率
    5.并以此设计带通滤波器,滤去杂波
    """
    ###识别所有局部峰值


    df=freqs[1]-freqs[0]  #计算频率分辨率

    #只保留大于0.05的峰值, peaks_indices为峰值索引,properties为峰值属性
    peaks_indices,properties = find_peaks(normalized_spectrum, height=0.05, distance=int(20/df))  # distance参数用于控制峰值之间的最小距离,避免检测到过于接近的峰值
    peaks_freqs = freqs[peaks_indices]  # 通过索引得到对应的频率值
    print("Detected peak frequencies (Hz):", np.round(peaks_freqs, 2)) #查看哪些频率初步入选,四舍五入的进行打印,不改变原值

    ###进行中点投票算法
    #列表,展示所有合法DTMF频率
    dtmf_freqs = np.array([697, 770, 852, 941, 1209, 1336, 1477])

    #存储所有合法的候选值
    votes = []
    vaild_pairs = []

    #遍历数组,先计算是否为合法候选值,进行投票记录
    for i in range(len(peaks_freqs)):
        for j in range(i + 1, len(peaks_freqs)):
            f1 = peaks_freqs[i]
            f2 = peaks_freqs[j]
            fm = (f2 - f1) / 2  # calculate the midpoint frequency

            if np.any(np.isclose(dtmf_freqs, abs(fm), atol=10)):  # check if the midpoint is close to any DTMF frequency
                fc=(f1 + f2) / 2  # calculate the carrier frequency
                votes.append(fc)  # 将合法的候选载波存储到votes列表中
                vaild_pairs.append((f1, f2,fm,fc))  # store the valid pair
            else:
                continue

    #进行投票统计
    votes = np.array(votes)

    if len(votes)==0:
        #print("No valid DTMF frequency pairs found.")
        raise ValueError("B1 failed: no valid frequency pairs.")
    else:
        counts=[]

        for fc in votes:
            count = np.sum(np.isclose(votes, fc, atol=10))  # count how many votes are close to this candidate
            counts.append(count)

        best_index = np.argmax(counts)  # find the index of the candidate with the most votes
        best_fc = votes[best_index]  # get the best candidate frequency

        #找到所有相近结果,排列取中位数,减小误差
        nearby_votes = votes[np.isclose(votes, best_fc, atol=10)]
        best_fc_median = np.median(nearby_votes)  # calculate the median

        print("Best candidate carrier frequency (Hz):", best_fc_median)
        print("Total votes for this candidate:", len(nearby_votes))

        for f1, f2, fm, fc in vaild_pairs:
            if np.isclose(fc, best_fc_median, atol=10):
                print(f"Valid pair: f1={f1:.2f} Hz, f2={f2:.2f} Hz, midpoint={fm:.2f} Hz, carrier={fc:.2f} Hz,frequency_like={(f2-f1)/2:.2f} Hz")

    ###自动识别选取十段音符发声片段绘制局部图
    #进行平滑处理,包络处理从而方便确定是否为发声或者静音状态
    window_size = int(0.02*fs)
    kernel = np.ones(window_size) / window_size

    envelope = np.convolve(np.abs(x), kernel, mode='same')  # compute the smoothed envelope of the signal

    #设置包络阈值,超过阈值的部分认为是音符发声片段
    quiet_level = np.percentile(envelope, 10)  # set the threshold at the 10th percentile of the envelope
    loud_level = np.percentile(envelope, 90)  # set the threshold at the 90th percentile of the envelope
    """
    设置自适应阈值,由于有基础噪声
    """
    threshold = (quiet_level + loud_level) / 2  # set the threshold as the average of quiet and loud levels

    #寻找激发态部分
    active=envelope > threshold  # create a boolean array indicating where the signal is above the threshold
    active_int=active.astype(int)  # convert boolean array to integer array for easier processing

    #寻找01改变点
    changes=np.diff(np.concatenate(([0],active_int,[0])))  # find the points where the signal changes from 0 to 1 or 1 to 0

    starts=np.where(changes==1)[0]  # find the start indices of active segments
    ends=np.where(changes==-1)[0]  # find the end indices of active segments

    #判断去除极小片段
    min_length = int(0.15 * fs)  # set minimum length of active segment to 50 ms
    segements=[]

    for start, end in zip(starts, ends):
        if end - start < min_length:
            continue  # skip segments that are too short
        segements.append((start, end))  # store the valid segments

    print("Detected active segments (start, end) in samples:", segements)

    #打印每段音符发声片段的起始和结束时间,enumerate用于获取索引和元素,方便打印
    for i, (start, end) in enumerate(segements):
        print(
            f"Tone {i+1}: "
            f"{start/fs:.3f} - {end/fs:.3f} s"
        )
    #把十张频谱放在一张图里
    fig, axes = plt.subplots(5, 2, figsize=(14, 10))  # create a 5x2 grid of subplots
    axes=axes.flatten()  # flatten the 2D array of axes for easier indexing
    N_win=int(0.2*fs)  # set the window size for FFT to 200 ms
    for i, (start, end) in enumerate(segements): 
        center = (start + end) // 2  # find the center of the segment
        left=center - N_win // 2  # calculate the left index for the FFT window
        right=center + N_win // 2  # calculate the right index for the FFT window
        segment_data = x[left:right]  # extract the segment data for FFT
        window=np.hanning(N_win)  # create a Hanning window for the segment
        segment_windowed = segment_data * window  # apply the window to the segment data
        segment_spectrum = np.abs(np.fft.rfft(segment_windowed))  # compute
        freqs_segment = np.fft.rfftfreq(N_win, 1/fs)  # compute the frequency bins for the segment

        ax=axes[i]  # get the current subplot axis
        ax.plot(freqs_segment, segment_spectrum)  # plot the spectrum of the segment
        ax.set_title(f"Tone {i+1}: {start/fs:.3f} - {end/fs:.3f} s")  # set the title of the subplot
        ax.set_xlabel("Frequency (Hz)")  # set the x-axis label 
        ax.set_ylabel("Magnitude")  # set the y-axis label
        ax.set_xlim(0, fs/2)  # limit the x-axis to half
        ax.grid(True)  # enable grid for better visualization
    plt.tight_layout()  # adjust layout to prevent overlap
    plt.savefig("practice_segments_spectrum.png", dpi=300)  # save the figure as
    plt.show()  # display the plot

    return float(best_fc_median), vaild_pairs,segements #返回传递函数
#让B1仍可单独运行
if __name__ == "__main__":
    fs, data = wavfile.read("practice.wav")
    run_b1(fs, data)

"""
B2理论学习
1.带通滤波器--频率筛选器
对于LTI系统 
y(t)=x(t)*h(t) ->Y(jw)=X(jw)H(jw)
fmax=1477Hz 则全部是落在[fc-1477,fc+1477]
初始量保护=100Hz
fl=fc-1477-100=2423Hz
fh=fc+1477+100=5577Hz
2.Buteerworth滤波器-生成通带相对平滑,没有通带波纹的滤波器
可使用: from scipy.signal import butter 创建

for instance:
sos = butter(
    4,
    [f_low, f_high],
    btype="bandpass",
    fs=fs,
    output="sos"
)

4	                Butterworth 原型滤波器阶数，控制频率响应的陡峭程度
[f_low, f_high]	    带通滤波的上下截止频率
btype="bandpass"	指定设计带通滤波器
fs=fs	            使用真实 WAV 的采样率，使截止频率以 Hz 表示
output="sos"	    使用二阶节形式保存滤波器系数，数值计算通常更稳定

"""

