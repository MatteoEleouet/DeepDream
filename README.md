# DeepDream

## Overview
This project showcases the application of the DeepDream algorithm using different convolutional neural networks (CNNs). The DeepDream algorithm, originally developed by researchers at Google, manipulates the features learned by a neural network to create dream-like, surreal images. This project applies DeepDream to a single input image using three different models: VGG19, Vision Transformer (ViT), and InceptionV3. The transformations at each iteration are compiled into videos to visualize the evolution of the dream-like features.

Three gif are generated, showcasing the transformations with each iteration for the VGG19, ViT, and InceptionV3 models. These videos provide a fascinating look at how each model perceives and transforms the input image.
![DeepDream Prince GIF](deepdream_prince.gif)
![DeepDream Paris GIF](deepdream_paris02.gif)
![DeepDream Wallpaper GIF](deepdream_wallpaper.gif)

## DeepDream Algorithm
DeepDream is a technique which uses a convolutional neural network to find and enhance patterns in images, creating a dream-like appearance. The algorithm iteratively adjusts the input image to increase the activation of certain layers in the network.

Reference: Mordvintsev, A., Olah, C., & Tyka, M. (2015). Inceptionism: Going Deeper into Neural Networks. Google Research Blog. Retrieved from https://research.googleblog.com/2015/06/inceptionism-going-deeper-into-neural.html

## Installation
To run the code, you need Python 3.x and the following dependencies:

- torch
- torchvision
- cv2 (OpenCV)
- numpy
- moviepy
- timm (for Vision Transformer)

1. Install `uv`:
    
    Windows:

    ```powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"```

  
    Mac or Linux:

    ```curl -LsSf https://astral.sh/uv/install.sh | sh```

2. Sync Dependancies:

    ```uv sync```
  



## Usage

1. Clone the repository.
2. Place the image you want to transform in the project directory.
3. Update img_path in the script with the path to your image.
4. Run the script:
```uv run deepdream.py```
5. The script will generate a video file deepdream_video.mp4 showing the transformation process for each model.

### Repository Structure
- **deepdream.py** : The main script with the DeepDream algorithm and video generation logic.
- **deepdream_video.mp4** : Video output of the transformations (generated after running the script).
- **input_image/your_image.jpg** : Example input image (replace with your image).

## License
This project is open-sourced under the MIT License. See the LICENSE file for more details.

## Acknowledgments
This project is inspired by the work of Alexander Mordvintsev, Christopher Olah, and Mike Tyka on DeepDream. The implementation utilizes PyTorch, OpenCV, and other open-source software.

```bibtex
@article{mordvintsev2015inceptionism,
  title={Inceptionism: Going Deeper into Neural Networks},
  author={Mordvintsev, Alexander and Olah, Christopher and Tyka, Mike},
  year={2015},
  url={https://research.googleblog.com/2015/06/inceptionism-going-deeper-into-neural.html}
}
```

```bibtex
@article{simonyan2014very,
  title={Very deep convolutional networks for large-scale image recognition},
  author={Simonyan, Karen and Zisserman, Andrew},
  journal={arXiv preprint arXiv:1409.1556},
  year={2014}
}
```

```bibtex
@article{szegedy2016rethinking,
  title={Rethinking the Inception Architecture for Computer Vision},
  author={Szegedy, Christian and Vanhoucke, Vincent and Ioffe, Sergey and Shlens, Jon and Wojna, Zbigniew},
  journal={arXiv preprint arXiv:1512.00567},
  year={2016}
}
```

```bibtex
@article{dosovitskiy2020image,
  title={An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale},
  author={Dosovitskiy, Alexey and Beyer, Lucas and Kolesnikov, Alexander and Weissenborn, Dirk and Zhai, Xiaohua and Unterthiner, Thomas and Dehghani, Mostafa and Minderer, Matthias and Heigold, Georg and Gelly, Sylvain and others},
  journal={arXiv preprint arXiv:2010.11929},
  year={2020}
}
```
