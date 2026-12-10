# Easy Viva Cheat Sheet — Skin Lesion Classification (Simple CNN vs. ResNet18)

**Student:** Md Sameul Hasan | **ID:** `232-35-334`

1. **Q: What is your project about?**  
   A: It classifies 7 types of skin lesions (like melanoma and benign moles) from dermatoscopic images using the HAM10000 dataset.

2. **Q: Why did you compare `SimpleCNN` and `ResNet18`?**  
   A: `SimpleCNN` shows how well a small 3-layer CNN trained from scratch performs, while `ResNet18` shows how **Transfer Learning** (ImageNet pretrained weights + skip connections) improves accuracy and convergence.

3. **Q: What does a Convolutional Layer (`Conv2d`) do?**  
   A: It slides small learnable filters (`3x3`) over the image to detect visual patterns like edges, colors, and lesion borders.

4. **Q: What is `MaxPool2d` and why do we use it?**  
   A: It downsamples feature maps (e.g., halves height and width), reducing computation and making features slightly invariant to small shifts.

5. **Q: Why do we use `BatchNorm2d` and `ReLU`?**  
   A: `BatchNorm2d` normalizes layer outputs to stabilize and speed up training; `ReLU` introduces non-linearity (`max(0, x)`) so the network can learn complex patterns.

6. **Q: What is a skip connection in `ResNet18`?**  
   A: It adds the input of a block directly to its output (`F(x) + x`), preventing vanishing gradients in deeper networks.

7. **Q: What is Transfer Learning?**  
   A: Reusing weights pretrained on a large dataset (ImageNet) and replacing only the final classification layer (`model.fc = nn.Linear(512, 7)`) for our 7 skin lesion classes.

8. **Q: Why did you use `CrossEntropyLoss` and `Adam`?**  
   A: `CrossEntropyLoss` is the standard loss for multi-class classification; `Adam` adapts learning rates per parameter for fast, reliable convergence.

9. **Q: How did you prevent overfitting?**  
   A: Using data augmentation (`RandomHorizontalFlip`, `RandomVerticalFlip`), `Dropout(0.3)`, and saving the checkpoint with the best **Validation Accuracy**.

10. **Q: Why did you split by `lesion_id` instead of random image splitting?**  
    A: HAM10000 has multiple photos of the same lesion. Grouping by `lesion_id` ensures the same lesion never appears in both training and testing (no data leakage).

11. **Q: What is a Confusion Matrix?**  
    A: A `7x7` table comparing true classes vs. predicted classes so we can see exactly which lesion types are confused with each other.

12. **Q: Why do we check Macro-F1 alongside Accuracy?**  
    A: HAM10000 is imbalanced (`nv` is ~67% of data). Accuracy favors the majority class, whereas Macro-F1 averages F1-score equally across all 7 classes.

13. **Q: What is the difference between Training, Validation, and Test sets?**  
    A: Training updates model weights, Validation selects the best model/hyperparameters, and Test measures final unbiased performance.

14. **Q: What are the limitations of this project?**  
    A: Class imbalance in HAM10000 and limited skin-tone diversity mean the model is a research prototype, not a standalone clinical diagnostic tool.

15. **Q: How can this project be extended?**  
    A: By using class-weighted loss for rare classes, adding Grad-CAM heatmaps for explainability, or deploying it via a web app.
