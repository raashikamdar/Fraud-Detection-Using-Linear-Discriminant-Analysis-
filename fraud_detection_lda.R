# Automobile Insurance Fraud Detection using Linear Discriminant Analysis
# Recreated from the project report by Raashi Kamdar.
# Expected input: fraud_oracle.csv in the project root directory.

# 1. Install/load required packages
required_packages <- c("MASS", "caret", "ggplot2", "pROC")
missing_packages <- required_packages[!vapply(required_packages, requireNamespace,
                                               logical(1), quietly = TRUE)]
if (length(missing_packages) > 0) {
  install.packages(missing_packages)
}

library(MASS)
library(caret)
library(ggplot2)
library(pROC)

# 2. Load and prepare the data
# Place fraud_oracle.csv in the same folder as this script.
df <- read.csv("fraud_oracle.csv", stringsAsFactors = TRUE)
df$FraudFound_P <- factor(df$FraudFound_P,
                          levels = c(0, 1),
                          labels = c("NoFraud", "Fraud"))

# 3. Select the six numeric predictors used in the report
vars <- c("WeekOfMonth", "Age", "RepNumber", "Deductible",
          "DriverRating", "Year", "FraudFound_P")
df <- df[, vars]

# Remove incomplete rows in the selected variables so the model can run.
df <- na.omit(df)

# 4. Split into 70% training and 30% testing data
set.seed(123)
idx <- createDataPartition(df$FraudFound_P, p = 0.7, list = FALSE)
train <- df[idx, ]
test <- df[-idx, ]

# 5. Fit the Linear Discriminant Analysis model
lda_model <- lda(FraudFound_P ~ ., data = train)
print(lda_model)

# 6. Predict the test set and evaluate classification performance
lda_pred <- predict(lda_model, test)
confusionMatrix(lda_pred$class,
                test$FraudFound_P,
                positive = "Fraud")

# 7. Plot the distribution of LD1 scores by actual class
scores <- data.frame(LD1 = lda_pred$x[, 1],
                     Class = test$FraudFound_P)

score_plot <- ggplot(scores, aes(x = LD1, fill = Class)) +
  geom_density(alpha = 0.5) +
  labs(title = "LDA Score Distribution by Class",
       x = "LD1", y = "Density") +
  theme_minimal()
print(score_plot)
ggsave("visualizations/lda_score_distribution.png",
       plot = score_plot, width = 8, height = 5, dpi = 300)

# 8. Generate and plot the ROC curve using fraud posterior probabilities
roc_obj <- roc(response = test$FraudFound_P,
               predictor = lda_pred$posterior[, "Fraud"],
               levels = c("NoFraud", "Fraud"),
               direction = "<")
plot(roc_obj,
     main = paste("LDA ROC - AUC =", round(as.numeric(auc(roc_obj)), 3)))

png("visualizations/lda_roc_curve.png", width = 900, height = 700)
plot(roc_obj,
     main = paste("LDA ROC - AUC =", round(as.numeric(auc(roc_obj)), 3)))
dev.off()

cat("\nROC-AUC:", round(as.numeric(auc(roc_obj)), 3), "\n")
