# Formal experiment summary

We benchmarked PCA plus multinomial logistic regression, ImageNet-pretrained ResNet18, non-distilled DeiT-Tiny, and Swin-T on seven-class DermaMNIST. DeiT-Tiny represents a lightweight ViT approach; Swin-T is a strong Transformer reference. Known corrected lesion groups were kept disjoint across training, validation, and test. Validation selected checkpoints; test inference followed a lock of all main and robustness checkpoints.

Deep models used three seeds, two head-training epochs and up to twenty full-parameter fine-tuning epochs, cosine learning rates, weighted cross-entropy, and validation-based early stopping. Within-lesion image probabilities were averaged before classification. Main test lesion Macro-F1 values, averaged across seeds for deep models, were PCA_LogReg: 0.350; ResNet18: 0.762; DeiT-Tiny: 0.781; Swin-T: 0.811.

The pre-specified seed-mean DeiT-Tiny-minus-ResNet18 Macro-F1 difference was 0.0190, with paired class-stratified lesion-bootstrap 95% CI [-0.0203, 0.0589]. The same resampled lesions were used across models and seeds for 2,000 replicates. These intervals describe lesion sampling conditional on trained models; training variability is reported separately as seed SD.

A fixed 50% training-lesion budget was evaluated for ResNet18 and DeiT-Tiny at seed zero. Per-class metrics, probability-based macro OVR AUC, confusion matrices and costs accompany the results. PCA training cost was measured on Mac CPU and neural training cost on Ubuntu CUDA, precluding a controlled hardware-efficiency ranking. Limited minority-class support, unknown patient independence, remaining unidentified duplicates, and differences in model size and pretraining restrict generalization and causal interpretations.
