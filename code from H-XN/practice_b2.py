import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter,sosfiltfilt,sosfreqz

def run_butter_bandpass(x,fs,fc,guard_hz=100,order=4):
    max_freq=1477

    f_low=fc-max_freq-guard_hz
    f_high=fc+max_freq+guard_hz
    
    if f_low <= 0 or f_high >= fs / 2:
        raise ValueError("Invalid bandpass frequency range")

    print(f"Estimated carrier:{fc:.2f}Hz")
    print(f"Bandpass filter range: {f_low:.2f}Hz - {f_high:.2f}Hz")

    #设计Butterworth带通滤波器
    sos=butter(
        order,
        [f_low,f_high],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    #应用滤波器 正向与反向各滤波以此,抵消相位变化,实现零相位滤波
    bandpassed_signal=sosfiltfilt(sos,np.asarray(x,dtype=float))

    ###进行幅频响应计算以及绘图
    #幅频响应:滤波器对于不同频率的影响(Magnitude Response)
    #计算频率响应
    response_freqs, H=sosfreqz(sos,worN=4096,fs=fs)

    effective_magnitude=np.abs(H)**2 #由于进行了两次滤波

    #进行绘图
    plt.figure(figsize=(10,4))

    plt.plot(response_freqs,effective_magnitude)
    plt.axvline(f_low, color="red", linestyle="--")
    plt.axvline(f_high, color="red", linestyle="--")

    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.title("Effective Bandpass Filter Response")
    plt.xlim(0, fs / 2)
    plt.ylim(0, 1.1)
    plt.grid(True)
    plt.tight_layout()

    plt.savefig("b2_bandpass_response.png", dpi=300)
    plt.show()

    return bandpassed_signal
"""
相干解调(Coherent Demodulation)
目前:x[n] -> x_bp[n]
公式推导:
x_bp(t)=ad(t)cos(2_pi_fct)
x_dmod(t)=x_bp(t)cos(2_pi_fc )
"""
#进行相干调节
#相干调节函数
#接受的数据分别是:1.带通滤波后的信号 2.采样率 3.B1自动估计出的载波频率
def run_demodulation(bandpassed_signal, fs, fc):

    N = len(bandpassed_signal)

    t = np.arange(N) / fs

    #生成载波
    carrier = np.cos(2 * np.pi * fc * t)

    #进行相乘,np支持数组的乘法,表示元素相乘
    demodulated_signal = bandpassed_signal * carrier

    return demodulated_signal



#低通滤波函数
def run_butter_lowpass(
        demodulated_signal,
        fs,
        cutoff=1800,
        order=4
):
    print(f"Lowpass cutoff:{cutoff:.2f} Hz")

    #设计低通滤波器
    """
    order	Filter Order	滤波器阶数，控制衰减的陡峭程度
    cutoff	Cutoff Frequency	截止频率，决定频率筛选的位置
    btype	Filter Type	指定滤波器类型
    fs	Sampling Frequency	原始信号的采样频率
    output	Output Format	指定滤波器系数的存储形式
    """
    sos=butter(
        order,
        cutoff,
        btype="lowpass",
        fs=fs,
        output="sos"
    )
    #进行低通滤波,得到复原频率
    recovered_signal=sosfiltfilt(
        sos,
        np.asarray(demodulated_signal,dtype=float)
    )

    #计算滤波的频率响应
    response_freqs,H=sosfreqz(
        sos,
        worN=4096,
        fs=fs
    )

    #计算滤波的幅度响应
    effective_magnitude=np.abs(H)**2

    #进行低通滤波器的响应图
    plt.figure(figsize=(10, 4))

    plt.plot(response_freqs, effective_magnitude)

    plt.axvline(
        cutoff,
        color="red",
        linestyle="--"
    )

    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.title("Effective Lowpass Filter Response")

    plt.xlim(0, fs / 2)
    plt.ylim(0, 1.1)
    plt.grid(True)
    plt.tight_layout()

    plt.savefig("b2_lowpass_response.png", dpi=300)
    plt.show()

    return recovered_signal

#进行与B1原始频率的频域对比图
def compare_spectra(x, recovered_signal, fs, segements):

    # Check the number of segments
    if len(segements) != 10:
        raise ValueError(
            f"Expected 10 segments, found {len(segements)}"
        )

    # Create ten subplots
    fig, axes = plt.subplots(5, 2, figsize=(14, 10))
    axes = axes.flatten()

    # Use the same FFT duration as B1
    N_win = int(0.20 * fs)

    window = np.hanning(N_win)
    freqs = np.fft.rfftfreq(N_win, 1/fs)

    for i, (start, end) in enumerate(segements):

        # Select the same time window as B1
        center = (start + end) // 2

        left = center - N_win // 2
        right = left + N_win

        if left < start or right > end:
            raise ValueError("Segment too short for FFT")

        # Extract the original and recovered signals
        segment_before = x[left:right]
        segment_after = recovered_signal[left:right]

        # Calculate local FFT spectra
        spectrum_before = np.abs(
            np.fft.rfft(segment_before * window)
        )

        spectrum_after = np.abs(
            np.fft.rfft(segment_after * window)
        )

        # Use a common normalization factor
        scale = np.max(spectrum_before)

        if scale > 0:
            spectrum_before /= scale
            spectrum_after /= scale

        # Plot the two spectra
        ax = axes[i]

        ax.plot(
            freqs,
            spectrum_before,
            label="Original",
            alpha=0.6
        )

        ax.plot(
            freqs,
            spectrum_after,
            label="Recovered"
        )

        ax.set_title(
            f"Tone {i+1}: {left/fs:.3f} - {right/fs:.3f} s"
        )

        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Relative Magnitude")

        ax.set_xlim(0, fs/2)
        ax.grid(True)

        ax.legend()

    plt.tight_layout()

    plt.savefig(
        "b2_10_spectra_comparison.png",
        dpi=300
    )

    plt.show()

#b2运行总函数
def run_b2(
        x,
        fs,
        fc,
        segements,
        guard_hz=100,
        order=4,
        lowpass_cutoff=1800
):
    #进行带通滤波
    bandpassed_signal=run_butter_bandpass(
        x,
        fs,
        fc,
        guard_hz,
        order
    )

    #进行相干解调
    demodulation_signal=run_demodulation(
        bandpassed_signal,
        fs,
        fc
    )

    #进行低通滤波
    recovered_signal=run_butter_lowpass(
        demodulation_signal,
        fs,
        lowpass_cutoff,
        order
    )
    #进行频域图对比
    compare_spectra(
        x,
        recovered_signal,
        fs,
        segements
    )

    #返回恢复的基带信号
    return recovered_signal


