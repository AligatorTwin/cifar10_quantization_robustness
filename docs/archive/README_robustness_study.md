# Attacks and corruptions on quantized models

Second study. Same models as the first one. Here we hit them with attacks and bad images.

Follows the RobustMQ paper.

## Files

• Robustness_vs_Quantization.ipynb : first version. Already run. Results inside.
• Robustness_vs_Quantization_v2.ipynb : new version. 7 models, more images, bugs fixed.

## What we throw at the models

Three kinds of noise, same split as the paper.

• Attacks. FGSM and PGD at three strengths. Perturbation budgets 1/255, 2/255, 4/255.
• Corruptions. 10 kinds, 3 levels each. Gaussian noise, shot noise, impulse noise, defocus blur, motion blur, zoom blur, brightness, contrast, pixelate, fog.
• Systematic noise. Image resize modes. Nearest, bilinear, bicubic, area.

## What is compared

• FP32. Plain 32 bit model.
• INT8 PTQ and INT8 QAT
• INT4 PTQ and INT4 QAT
• INT2 PTQ and INT2 QAT
• PTQ means quantized after training. QAT means trained with the rounding inside the loop.

## The numbers we report

• ACC : clean accuracy
• AR : accuracy under one attack
• AAI : relative drop from ACC
• WCAR : accuracy when no attack in the set works
• mNR : mean accuracy over every corruption
• NCI : relative drop over corruptions
• SR : spread of accuracy across resize modes

## How to run it

• Colab. T4 GPU. Run all.
• About 20 minutes on a GPU.
• On CPU it still runs. Fewer images, weaker model, much slower.
• v2 drops the image count on its own if it sees a CPU or resnet18.

## Results from v1

• 32 bit : 64.2 percent clean
• 8 bit : 64.1 percent clean
• 4 bit : 61.5 percent clean
• only 1000 images, and it ran on CPU so the model was weaker than planned

## What v1 showed

• 8 bit is the same as 32 bit. Gap is inside the noise.
• 4 bit loses about 2.5 points clean and a bit more under noise.
• Natural robustness matched the paper. 32 bit beats 8 bit beats 4 bit.
• Adversarial robustness did not match. Paper says fewer bits are tougher. We got the opposite.
• Reason. The paper used QAT models. v1 used PTQ models. QAT is where the attack gain comes from.
• Bug 1. Transfer matrix diagonal printed 0.0. Never written. Fixed in v2.
• Bug 2. Bilinear resize scored worse than nearest. That was a grid alignment problem, not real. Fixed with antialias.
• Attacks carry over almost perfectly between precisions. The three models are nearly the same function.

## What to look for in v2

• Does QAT int8 beat FP32 under attack. Paper says it should.
• Does 2 bit lose more than 4 bit. It should lose more.
• Does natural robustness still fall with fewer bits. It did in v1.
• Always read WCAR next to ACC. A weak model is not a tough model.

## Watch out

• CIFAR 10, not ImageNet. Small model. One seed only.
• 10 corruptions, not the 15 in the paper.
• int8 attacks run on a float copy. int8 kernels have no gradients.
• resnet18 path is new and barely tested.
• 5000 images gives about 0.6 point of error. Under 1.2 points means nothing.
