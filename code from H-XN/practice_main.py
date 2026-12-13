import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

#Import function from b1,b2 and b3
from practice_b1 import run_b1
from practice_b2 import run_b2
from practice_b3 import run_b3



# 输出逐位识别记录
def print_records(records):

    print("\n================ Recognition Table ================")

    # 输出表头
    print(
        f"{'Index':<8}"
        f"{'Start(s)':>12}"
        f"{'End(s)':>12}"
        f"{'Low(Hz)':>12}"
        f"{'High(Hz)':>12}"
        f"{'Digit':>8}"
    )

    print("-" * 64)

    # 输出每个音符的识别信息
    for record in records:

        print(
            f"{record['index']:<8}"
            f"{record['start_time']:>12.3f}"
            f"{record['end_time']:>12.3f}"
            f"{record['low_peak']:>12.2f}"
            f"{record['high_peak']:>12.2f}"
            f"{record['digit']:>8}"
        )

    print("-" * 64)


def main():

    #实验参数设置
    guard_hz=100
    filter_order=4

    #改变参数
    lowpass_cutoff=1800 
    fft_window_duration = 0.20


    # 是否保存最终密码
    save_message = True


    #第一步:读取原始波并返回数据
    fs,data=wavfile.read("practice.wav")
    x=data.astype(float)

    print(f"Sampling frequency:{fs} Hz")
    print(f"Number of samples:{len(x)}")

    #第二步,完整运行B1程序,初步处理数据, 完成B1要求
    print("========================B1 Start=========================")
    fc,valid_pairs,segements=run_b1(fs,x)
    print("========================B1 Finished======================")

    print(f"Estimated carrier:{fc:.2f} Hz")
    print(f"Vaild frequency pairs:{len(valid_pairs)}")
    print(f"Detected segment:{len(segements)}")

    #第三步,完整运行B2程序
    print("========================B2 Start=========================")

    recovered_signal =run_b2(
        x,
        fs,
        fc,
        segements,
        guard_hz=guard_hz,
        order=filter_order,
        lowpass_cutoff=lowpass_cutoff
    )

    print("========================B2 Finished=========================")

    # 第四步：执行B3
    print("========================B3 Start=========================")

    message, records = run_b3(
        recovered_signal,
        fs,
        fft_window_duration=fft_window_duration
    )

    print(f"Final decoded message: {message}")

    print("========================B3 Finished=========================")

        # 第五步：输出逐位识别表
    print_records(records)

    # 输出最终识别结果
    print(f"Final decoded message: {message}")

    # 第六步：检查结果并保存文件
    if len(message) == 10 and message.isdigit():

        print("Valid decoded message")

        if save_message:
            with open(
                "decoded_message.txt",
                "w",
                encoding="utf-8"
            ) as file:
                file.write(message + "\n")

            print("Message saved to decoded_message.txt")

    else:
        print("Warning: Invalid decoded message")
        print("Result file was not updated")


    


    print("========================Main Finished=========================")

    

if __name__ == "__main__":
    main()







    