# Detecting AI-Generated Images Beyond the Training Generator: How Well Do Detectors Generalise to Unseen Generators?

## Project idea:

Tools that detect AI-generated images usually work very well on images from the generators they were trained on, but they often do much worse on generators they have not seen before, or on images that have been compressed or resized, like the ones we find on social media. In this project, we want to look at this problem by training our own detectors. We frame this essentially as a domain adaptation problem, where the "source domain" consists of images from seen generators, and the "target domain" consists of unseen generators or degraded images. The main question is how well a detector trained on some generators works on new ones, and what can help it work better.

To address this, instead of a standard binary classification trained on both real and fake images (which tends to learn generator-specific shortcuts), we propose to shift the focus towards the properties of real images using two specific strategies:
First, we will frame the task as a One-Class Classification (Anomaly Detection) problem, training a model exclusively on real images to learn the distribution of "normal" photographic data. At test time, AI-generated images from unseen generators will be detected as anomalies (out-of-distribution samples), which intrinsically removes the dependency on training generators. 

Second, we will investigate a Frozen Foundation Model approach to bypass generator-specific shortcuts. Instead of fine-tuning an encoder on AI-generated images (which inevitably learns the artifacts of the training generators), we will use a large, pre-trained vision model (such as CLIP or DINOv2) as a frozen feature extractor. By freezing all weights of the backbone and training only a lightweight linear classification head on top of it, we force the model to rely exclusively on generic, semantic representations. To further improve generalization to unseen generators, we will apply aggressive data augmentations (such as heavy JPEG compression and blurring) during the training of this classifier. This destroys high-frequency artifacts and forces the model to focus on robust, semantic inconsistencies rather than generator-specific low-level patterns.

We will compare these two approaches to a standard baseline (a small CNN trained from scratch) on unseen generators. We will evaluate real and fake images separately to detect shortcuts and test the robustness of these detectors to image compression. For us, a detector that fails on new generators is not a bad result, since our goal is a clear analysis of when and why detectors fail, not a new state-of-the-art detector.
Data set(s)

GenImage (Zhu et al., 2023; https://github.com/weili-thu/genimage). It has over one million pairs of real and AI-generated images. The real images come from ImageNet and the fake ones from several generators, such as Midjourney, Stable Diffusion, ADM, GLIDE, Wukong, VQDM and BigGAN. We think it is a good fit because all generators use the same 1000 ImageNet classes, so the differences between generators are not caused by different image content, and the benchmark already has cross-generator and degraded-image tasks that we can build on. Since the dataset is very large, we expect to use only a subset.
Papers to read

[1] S.-Y. Wang, O. Wang, R. Zhang, A. Owens, A. A. Efros. CNN-generated images are surprisingly easy to spot… for now. CVPR 2020. arXiv:1912.11035.
[2] U. Ojha, Y. Li, Y. J. Lee. Towards Universal Fake Image Detectors that Generalize Across Generative Models. CVPR 2023. arXiv:2302.10174.
[3] M. Zhu, H. Chen, Q. Yan, X. Huang, G. Lin, W. Li, Z. Tu, H. Hu, J. Hu, Y. Wang. GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image. NeurIPS 2023. arXiv:2306.08571.
[4] R. M. Mamede, P. C. Neto, A. F. Sequeira. What Makes Adversarial Examples Transfer Across Deepfake Detectors? arXiv:2609.10002, 2026.
