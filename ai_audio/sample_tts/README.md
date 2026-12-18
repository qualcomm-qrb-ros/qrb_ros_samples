<div >
  <h1>Samples TTS	</h1>
  <p align="center">
</div>

![](./resource/output.png)

---

## 👋 Overview

The ` tts` sample enables a function that Text-to-Speech case with qrb ros nodes.

It receives the string input by subscription with '/qrb_speaker' and playback audio.

This figure contains the basic messages and data transfer channels, with ROS node.

![](./resource/pipeline.png)



Details workflow <img src="./resource/workflow.png" style="zoom:75%;" />



## 🔎 Table of contents

  * [Used ROS Topics](#-used-ros-topics)
  * [Supported targets](#-supported-targets)
  * [Build from source](#-build-from-source)
  * [Contributing](#-contributing)
  * [Contributors](#%EF%B8%8F-contributors)
  * [FAQs](#-faqs)
  * [License](#-license)

## ⚓ Used ROS Topics 

| ROS Topic      | Type                    | Published By |
| -------------- | ----------------------- | ------------ |
| `/qrb_speaker` | `std_msgs::msg::String` | qrb ros tts  |

## 🎯 Supported targets

<table >
  <tr>
    <th>Development Hardware</th>
     <td>Qualcomm Dragonwing™ IQ-9075 EVK</td>
  </tr>
  <tr>
    <th>Hardware Overview</th>
    <th><a href="https://www.qualcomm.com/products/internet-of-things/industrial-processors/iq9-series/iq-9075"><img src="https://s7d1.scene7.com/is/image/dmqualcommprod/dragonwing-IQ-9075-EVK?$QC_Responsive$&fmt=png-alpha" width="160"></a></th>
  </tr>
  <tr>
    <th>USB Sound Support</th>
    <td>USB Speaker(example: Wheeltec V20 USB SOUND)</td>
  </tr>
</table>





## 👨‍💻 Build from source

<details>
  <summary>Build from source details</summary>

Download Model from  AI Hub: https://aihub.qualcomm.com/iot/models/melotts_en?searchTerm=TTS,unzip . Models include bert_en_tokenizer.bin, bert_normalizer.bin, bert_wrapper.bin, encoder.bin, flow.bin, decoder.bin

```
sudo mkdir /opt/model 
cd /opt/model

#for IQ9
wget https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/melotts_en/releases/v0.62.2/melotts_en-voice_ai-mixed_with_float-qualcomm_qcs9075.zip
unzip melotts_en-voice_ai-mixed_with_float-qualcomm_qcs9075.zip
mv melotts_en-voice_ai-mixed_with_float-qualcomm_qcs9075/* .
```
![](./resource/output.png)

Install dependencies

```
sudo apt install -y software-properties-common
sudo add-apt-repository ppa:ubuntu-qcom-iot/qcom-ppa
sudo apt update
sudo apt install -y libqnn-dev libqnn1
sudo apt install -y libpulse-dev
```

Download the source code and build with colcon

```bash
git clone https://github.com/qualcomm-qrb-ros/qrb_ros_samples.git --branch main --single-branch --depth 1
cd qrb_ros_samples/ai_audio/sample_tts
colcon build
source env.sh
source ./install/setup.sh
```

Run the sample env on device

```
ros2 launch qrb_ros_tts qrb_ros_tts.py

# connect USB speaker to device with USB TypeA to Type C converter

#open another terminal to send input text
ros2 topic pub /qrb_speaker std_msgs/String "{data: 'Hello World'}"

```



</details>

## 🤝 Contributing

We love community contributions! Get started by reading our [CONTRIBUTING.md](CONTRIBUTING.md).<br>
Feel free to create an issue for bug report, feature requests or any discussion💡.

## ❤️ Contributors

Thanks to all our contributors who have helped make this project better!

<table>
  <tr>
    <td align="center"><a href="https://github.com/ThomasChen1296"><img src="https://avatars.githubusercontent.com/u/70253945?v=4&size=64" width="100" height="100" alt="ThomasChen1296"/><br /><sub><b>ThomasChen1296</b></sub></a></td>
  </tr>
</table>




## ❔ FAQs

<details>
<summary>NA</summary><br>
</details>




## 📜 License

Project is licensed under the [BSD-3-Clause](https://spdx.org/licenses/BSD-3-Clause.html) License. See [LICENSE](./LICENSE) for the full license text.

