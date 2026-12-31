# Expanded DeepDream

This project showcases the application of the DeepDream algorithm using different convolutional neural networks (CNNs). The DeepDream algorithm, originally developed by researchers at Google, manipulates the features learned by a neural network to create dream-like, surreal images. This project applies DeepDream to a single input image using three different models: VGG19, Vision Transformer (ViT), and InceptionV3. The transformations at each iteration are compiled into videos to visualize the evolution of the dream-like features.

Three gif are generated, showcasing the transformations with each iteration for the VGG19, ViT, and InceptionV3 models. These videos provide a fascinating look at how each model perceives and transforms the input image.

This is a fork of [MatteoEleouet/DeepDream](https://github.com/MatteoEleouet/DeepDream). The original project provides the three-model comparison and video layout.

## What changed in this fork

- Added normalized gradient ascent as the default optimizer.
- Added command-line options for frame count, optimization steps per frame, and learning rate.
- Added dependency management with [uv](https://docs.astral.sh/uv/).
- Added CUDA diagnostics at startup and enabled cuDNN benchmarking for the fixed input size.
- Updated VGG19 and InceptionV3 to use TorchVision’s weights API.


## DeepDream Algorithm
DeepDream is a technique which uses a convolutional neural network to find and enhance patterns in images, creating a dream-like appearance. The algorithm iteratively adjusts the input image to increase the activation of certain layers in the network.

Reference: Mordvintsev, A., Olah, C., & Tyka, M. (2015). Inceptionism: Going Deeper into Neural Networks. Google Research Blog. Retrieved from https://research.googleblog.com/2015/06/inceptionism-going-deeper-into-neural.html

## Quick start

You’ll need [uv](https://docs.astral.sh/uv/getting-started/installation/), an NVIDIA GPU with a compatible driver, and a CUDA-enabled build of [PyTorch](https://pytorch.org/get-started/locally/). The script uses the first visible CUDA device (`cuda:0`) and exits if CUDA is unavailable.

Clone this fork, open a terminal in the repository root, and install the dependencies.

```sh
uv sync
```

Save your input image as `image_input/wallpaper1.jpg`, or change `img_path` in [deepdream.py](deepdream.py). The script resizes the image to 224 × 224 pixels. Crop it to a square first to avoid stretching.

```sh
uv run deepdream.py
```

The first run downloads pretrained weights if they aren’t already cached. The script writes `deepdream_video.mp4` in the working directory. Save or rename the video before running another comparison.

## Command-line options

| Flag | Default | Effect |
| --- | --- | --- |
| `-a`, `--adam` | Off | Use Adam instead of normalized gradient ascent. |
| `-mi`, `--modelIter` | `200` | Frames generated per model. All three models share the same video timeline. |
| `-fi`, `--frameIter` | `15` | Optimization steps between saved frames. |
| `-lr`, `--learningRate` | `0.02` or `0.005` with Adam | Step size for the selected optimizer. |

At the defaults, each model takes 3,000 optimization steps. The resulting video has 200 frames at 30 fps and runs for about 6.7 seconds. Increase `--modelIter` for a longer video or `--frameIter` for more optimization between frames.

### Examples

Generate a two-second preview with three steps per frame.

```sh
uv run deepdream.py -mi 60 -fi 3
```

Run the same preview with Adam and an explicit learning rate.

```sh
uv run deepdream.py --adam -mi 60 -fi 3 -lr 0.001
```

Show all options.

```sh
uv run deepdream.py --help
```

## Example animations

These GIFs illustrate the original project’s comparisons. The script generates one MP4 per run.

![Three models transforming a portrait of Prince](deepdream_prince.gif)

<details>
<summary>More examples</summary>

![Three models transforming a photograph of Paris](deepdream_paris02.gif)

![Three models transforming a wallpaper image](deepdream_wallpaper.gif)

</details>

## Credits and references

Thanks to [MatteoEleouet](https://github.com/MatteoEleouet) for the original implementation.

- Alexander Mordvintsev, Christopher Olah, and Mike Tyka (2015). [Inceptionism: Going Deeper into Neural Networks](https://research.googleblog.com/2015/06/inceptionism-going-deeper-into-neural.html).
- Karen Simonyan and Andrew Zisserman (2014). [Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556).
- Christian Szegedy et al. (2016). [Rethinking the Inception Architecture for Computer Vision](https://arxiv.org/abs/1512.00567).
- Alexey Dosovitskiy et al. (2020). [An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929).

## License

See the [license for this fork](LICENSE) and the [original project’s license](https://github.com/MatteoEleouet/DeepDream/blob/main/LICENSE).

