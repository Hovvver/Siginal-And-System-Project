import numpy as np  
import matplotlib.pyplot as plt

def detect_segments(recovered_signal,fs,threshold_ratio=0.5):

    #进行平滑幅度包络计算
    window_size=int(0.02*fs)

    kernel=np.ones(window_size)/window_size

    envelope=np.convolve(
        np.abs(recovered_signal),
        kernel,
        mode="same"
    )

    #进行自适应阈值
    quiet_level=np.percentile(envelope,10)
    loud_level=np.percentile(envelope,90)

    threshold=quiet_level+threshold_ratio*(loud_level-quiet_level)

    #判断发声状态
    active=envelope>threshold

    active_int= active.astype(int)

    #寻找发声变化点
    change=np.diff(np.concatenate(([0],active_int,[0])))

    starts=np.where(change==1)[0]
    ends=np.where(change==-1)[0]

    #删除持续时间过短的区间
    min_length=int(0.15 *fs)
    segements=[]

    for start,end in zip(starts,ends):
        if end-start<min_length:
            continue
        segements.append((start,end))

    # 检查输出结果
    print(f"Detected segments:{len(segements)}")

    for i,(start,end) in enumerate(segements):
        print(
            f"Tone {i+1}: "
            f"{start/fs:.3f} - {end/fs:.3f} s, "
            f"Duration: {(end-start)/fs:.3f} s"
        )

    return segements,envelope,threshold

#绘制检测结果的图
def plot_detected_segments(
    recovered_signal,
    fs,
    segments,
    envelope,
    threshold
):

    t = np.arange(len(recovered_signal)) / fs

    fig, axes = plt.subplots(
        2, 1,
        figsize=(12, 7),
        sharex=True
    )

    # 第一张图：恢复后的时域波形
    axes[0].plot(t, recovered_signal)

    axes[0].set_title("Recovered Baseband Signal")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(True)

    # 第二张图：平滑包络
    axes[1].plot(t, envelope, label="Envelope")

    axes[1].axhline(
        threshold,
        color="red",
        linestyle="--",
        label="Threshold"
    )

    # 标记检测到的每个音符区间
    for start, end in segments:

        axes[0].axvspan(
            start/fs,
            end/fs,
            alpha=0.15,
            color="green"
        )

        axes[1].axvspan(
            start/fs,
            end/fs,
            alpha=0.15,
            color="green"
        )

    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Envelope")
    axes[1].set_title("Automatic Tone Detection")
    axes[1].grid(True)
    axes[1].legend()

    plt.tight_layout()

    plt.savefig(
        "b3_recovered_waveform.png",
        dpi=300
    )

    plt.show()




# DTMF数字识别函数
def recognize_digits(
    recovered_signal,
    fs,
    segments,
    fft_window_duration=0.20,
    frequency_tolerance=20
):

    # 设置FFT分析窗
    N_win = int(fft_window_duration * fs)

    window = np.hanning(N_win)

    freqs = np.fft.rfftfreq(N_win, 1/fs)

    # 设置低频与高频搜索范围
    low_mask = (freqs >= 650) & (freqs <= 1000)

    high_mask = (freqs >= 1150) & (freqs <= 1550)

    # 创建十张局部频谱图
    fig, axes = plt.subplots(
        5, 2, figsize=(14, 10)
    )

    axes = axes.flatten()

    # DTMF标准频率
    low_freqs = np.array([697, 770, 852, 941])

    high_freqs = np.array([1209, 1336, 1477])

    # DTMF数字对应表
    dtmf_table = [
        ["1", "2", "3"],
        ["4", "5", "6"],
        ["7", "8", "9"],
        ["?", "0", "?"]
    ]

    #存储识别出来的数字
    digits = []
    # 存储每个音符的详细识别信息
    records = []

    # 逐个音符进行分析
    for i, (start, end) in enumerate(segments):

        # 检查音符长度是否足够
        if end - start < N_win:
            raise ValueError("Segment too short for FFT")

        # 截取中间稳态片段
        center = (start + end) // 2

        left = center - N_win // 2
        right = left + N_win

        segment_data = recovered_signal[left:right]

        # Hann加窗
        segment_windowed = segment_data * window

        # FFT
        spectrum = np.abs(
            np.fft.rfft(segment_windowed)
        )
        # 搜索低频峰值
        low_search_freqs = freqs[low_mask]
        low_spectrum = spectrum[low_mask]

        low_peak = low_search_freqs[np.argmax(low_spectrum)]

        # 搜索高频峰值
        high_search_freqs = freqs[high_mask]
        high_spectrum = spectrum[high_mask]

        high_peak = high_search_freqs[np.argmax(high_spectrum)]

        # 匹配最近的DTMF标准频率
        low_index = np.argmin(
            np.abs(low_freqs - low_peak)
        )

        high_index = np.argmin(
            np.abs(high_freqs - high_peak)
        )

        matched_low = low_freqs[low_index]

        matched_high = high_freqs[high_index]

        # 计算频率匹配误差
        low_error = abs(low_peak - matched_low)

        high_error = abs(high_peak - matched_high)

        # 判断是否合法并查表
        if (
            low_error > frequency_tolerance
            or high_error > frequency_tolerance
        ):
            digit = "?"
        else:
            digit = dtmf_table[low_index][high_index]

        #在后面增加数字
        digits.append(digit)
        #记录当前音符详细信息
        # 记录当前音符的详细信息
        record = {
            "index": i + 1,
            "start_time": start / fs,
            "end_time": end / fs,
            "low_peak": float(low_peak),
            "high_peak": float(high_peak),
            "matched_low": int(matched_low),
            "matched_high": int(matched_high),
            "digit": digit
        }

        records.append(record)


        print(
            f"Tone {i+1}: "
            f"Low={low_peak:.2f} Hz, "
            f"High={high_peak:.2f} Hz, "
            f"Digit={digit}"
        )


        # 绘制局部频谱
        ax = axes[i]

        ax.plot(freqs, spectrum)

        ax.set_title(f"Tone {i+1}")

        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Magnitude")

        ax.set_xlim(0, 1800)
        ax.grid(True)

    plt.tight_layout()

    plt.savefig("b3_local_spectra.png", dpi=300)

    plt.show()
     # 将识别出的数字合并成字符串
    message = "".join(digits)

    print(f"Decoded message: {message}")

    # 返回最终数字及详细识别记录
    return message, records


def run_b3(recovered_signal,fs,fft_window_duration=0.20):
    # 1. 重新自动分段
    segments, envelope, threshold = detect_segments(
        recovered_signal,
        fs
    )

    # 2. 绘制自动分段结果
    plot_detected_segments(
        recovered_signal,
        fs,
        segments,
        envelope,
        threshold
    )

    # 进行FFT与DTMF数字识别
    message, records = recognize_digits(
        recovered_signal,
        fs,
        segments,
        fft_window_duration=fft_window_duration
    )

    # 5. 返回最终结果
    return message, records





