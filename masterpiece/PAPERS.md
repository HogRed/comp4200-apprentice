# Suggested papers

Nine papers whose methods join vision and language and can be built at laptop + free-GPU scale.
You may use one of these or go beyond the list. Each entry says what to build by hand and a
scale that fits. "Frozen" means you load a pretrained model and do not train it; "the toy data"
means the shapes and captions that `toy_captioner/` draws, which you can grow (more shapes, more
colours, questions as well as captions) as far as your project needs.

All links were opened on 2026-12-13.

## Captioning

1. **Show and Tell: A Neural Image Caption Generator.** Vinyals, Toshev, Bengio & Erhan. CVPR 2015.
   [CVF open access](https://openaccess.thecvf.com/content_cvpr_2015/html/Vinyals_Show_and_Tell_2015_CVPR_paper.html) ·
   [arXiv](https://arxiv.org/abs/1411.4555)
   *Build:* the LSTM decoder that reads one image vector and writes the caption, and beam search
   (keep the k best partial captions at each step, not only the single best word; with k = 1 it
   is the greedy decoding the toy captioner uses).
   *Scale:* a frozen pretrained CNN for the image vector; a few thousand captioned photos, or the
   toy data; trains on a laptop.

2. **Show, Attend and Tell: Neural Image Caption Generation with Visual Attention.** Xu et al.
   ICML 2015. [PMLR](https://proceedings.mlr.press/v37/xuc15.html) ·
   [arXiv](https://arxiv.org/abs/1502.03044)
   *Build:* attention over the CNN's last feature map, a grid with one vector per image region:
   at every word the decoder scores each region and takes a softmax-weighted average of their
   vectors, the same weighting as week 7's attention. Then draw those weights over the image.
   *Scale:* as Show and Tell; the attention maps are the demo.

3. **ClipCap: CLIP Prefix for Image Captioning.** Mokady, Hertz & Bermano. 2021.
   [arXiv](https://arxiv.org/abs/2111.09734)
   *Build:* the mapping network that turns one CLIP image embedding into several prefix vectors
   (vectors placed in front of the caption's word embeddings as if they were its first words; see
   [`toy_captioner/README.md`](toy_captioner/README.md)), and its training through a language
   model.
   *Scale:* frozen CLIP image embeddings computed once and saved; as the language model, your own
   GPT (built in week 9, trained in week 10), with GPT-2's weights loaded into it in week 11; a free T4 for the training. The toy captioner is this idea at toy size.

## Joint embeddings

4. **Learning Transferable Visual Models From Natural Language Supervision (CLIP).** Radford et al.
   2021. [arXiv](https://arxiv.org/abs/2103.00020)
   *Build:* the contrastive loss (in a batch of N image-caption pairs, score every image against
   every caption and train with cross-entropy so each image picks its own caption out of the N),
   an image encoder and a text encoder trained together, and zero-shot classification (embed a
   prompt such as "a photo of a red circle" for each class and pick the class whose prompt scores
   highest with the image, with no training on those classes).
   *Scale:* small encoders (a few convolution layers, a two-layer transformer) on the toy data or
   a few thousand captioned photos. Week 14 builds CLIP-style joint embeddings in class.

## Questions about images

5. **VQA: Visual Question Answering.** Antol, Agrawal, Lu, Mitchell, Batra, Zitnick & Parikh.
   ICCV 2015.
   [CVF open access](https://openaccess.thecvf.com/content_iccv_2015/html/Antol_VQA_Visual_Question_ICCV_2015_paper.html)
   (cite this version: the later arXiv revisions list the authors in a different order)
   *Build:* the image encoder, the question encoder, how they are combined, and a classifier that
   picks the answer from a fixed list of the most common answers (the paper uses the top 1,000),
   so answering is classification, as in week 1, not text generation; a question-only baseline to
   beat.
   *Scale:* a small subset of the real data with a frozen image encoder, or questions generated
   from the toy data ("what colour is the left shape?").

6. **FiLM: Visual Reasoning with a General Conditioning Layer.** Perez, Strub, de Vries, Dumoulin
   & Courville. AAAI 2018. [arXiv](https://arxiv.org/abs/1709.07871)
   *Build:* the FiLM layer (the question scales and shifts each image feature channel) and the
   network that reads the question to produce those scales and shifts.
   *Scale:* synthetic shapes with generated questions; trains on a laptop.

7. **A simple neural network module for relational reasoning.** Santoro et al. NeurIPS 2017.
   [NeurIPS](https://papers.nips.cc/paper/2017/hash/e6acf4b0f69f6f6e60e9a815938aa1ff-Abstract.html) ·
   [arXiv](https://arxiv.org/abs/1706.01427)
   *Build:* the relation network, which scores every pair of objects together with the question
   and sums the results.
   *Scale:* the paper's Sort-of-CLEVR, a synthetic set of coloured shapes with questions, which
   you can generate yourself and train on a laptop.

## Language that drives images, and images that drive language models

8. **Classifier-Free Diffusion Guidance.** Ho & Salimans. 2022.
   [arXiv](https://arxiv.org/abs/2207.12598)
   *Build:* a diffusion model whose caption is replaced by an empty caption at random during
   training (for example on 10% of steps), so one network learns both; and the guided step,
   which predicts the noise twice (with the caption and with the empty one) and uses
   uncond + w·(cond − uncond), the rule week 5 deck 03 named with w = 7.5. The paper
   conditions on class labels; your project conditions on a caption, which makes it vision +
   language. It builds on your diffusion work in weeks 4-5.
   *Scale:* small images, such as the toy data's 32×32 shapes with their captions as prompts;
   a free T4 for training.

9. **Visual Instruction Tuning (LLaVA).** Liu, Li, Wu & Lee. NeurIPS 2023.
   [arXiv](https://arxiv.org/abs/2304.08485)
   *Build:* the projector that maps image features into the language model's embedding space,
   and its two training stages: the projector alone first, then the projector and the language
   model together on instruction-and-answer pairs.
   *Scale:* the projector idea at small size: a frozen image encoder, your own GPT (with GPT-2's
   weights loaded into it in week 11, if you like), and instruction data you generate (for example from the toy data's captions).
