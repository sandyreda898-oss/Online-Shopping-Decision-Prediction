# =====================================================================
# Online Shoppers Purchasing Intention - Cleaning + Analysis in R
# =====================================================================
# install.packages(c("tidyverse", "janitor", "corrplot", "caret", "pROC", "randomForest"))

library(tidyverse)
library(janitor)
library(corrplot)
library(caret)
library(pROC)
library(randomForest)

if (!dir.exists("plots")) dir.create("plots")

# ---------------------------------------------------------------------
# 1. LOAD
# ---------------------------------------------------------------------
raw <- read_csv("online_shoppers_intention.csv", show_col_types = FALSE)
glimpse(raw)
cat("Rows:", nrow(raw), " Cols:", ncol(raw), "\n")

# ---------------------------------------------------------------------
# 2. CLEAN
# ---------------------------------------------------------------------
df <- raw %>% clean_names()

# 2.1 missing values
print(colSums(is.na(df)))

# 2.2 duplicates (125 found in this file)
cat("Duplicate rows:", sum(duplicated(df)), "\n")
df <- df %>% distinct()

# 2.3 fix month naming ("June" vs 3-letter abbreviations) + ordered factor
#     NOTE: dataset has no Jan and no Apr
df <- df %>%
  mutate(
    month = recode(month, "June" = "Jun"),
    month = factor(month,
                   levels = c("Feb","Mar","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"),
                   ordered = TRUE)
  )

# 2.4 types: categorical codes -> factors, logicals -> factors
df <- df %>%
  mutate(
    across(c(operating_systems, browser, region, traffic_type), as.factor),
    visitor_type = as.factor(visitor_type),
    weekend  = as.factor(weekend),
    revenue  = factor(revenue, levels = c(FALSE, TRUE), labels = c("No", "Yes"))
  )

# 2.5 sanity checks (negative values / impossible rates)
stopifnot(all(df$administrative_duration >= 0),
          all(df$informational_duration  >= 0),
          all(df$product_related_duration >= 0),
          all(df$bounce_rates >= 0 & df$bounce_rates <= 1),
          all(df$exit_rates   >= 0 & df$exit_rates   <= 1))

# 2.6 feature engineering
df <- df %>%
  mutate(
    total_pages    = administrative + informational + product_related,
    total_duration = administrative_duration + informational_duration + product_related_duration,
    has_page_value = page_values > 0,
    quarter = case_when(month %in% c("Feb","Mar") ~ "Q1",
                        month %in% c("May","Jun") ~ "Q2",
                        month %in% c("Jul","Aug","Sep") ~ "Q3",
                        TRUE ~ "Q4")
  )

# 2.7 outliers: flag (IQR rule) but DO NOT delete - long sessions are real behaviour
num_cols <- df %>% select(where(is.numeric)) %>% names()
outlier_summary <- map_dfr(num_cols, function(v) {
  x <- df[[v]]; q <- quantile(x, c(.25, .75)); iqr <- diff(q)
  tibble(variable = v, n_outliers = sum(x < q[1] - 1.5*iqr | x > q[2] + 1.5*iqr))
})
print(outlier_summary)

write_csv(df, "online_shoppers_clean.csv")
cat("Clean rows:", nrow(df), "\n")

# ---------------------------------------------------------------------
# 3. EXPLORATORY ANALYSIS
# ---------------------------------------------------------------------
summary(df)

# 3.1 overall conversion
conv <- df %>% count(revenue) %>% mutate(pct = round(100 * n / sum(n), 1))
print(conv)   # classes are imbalanced (~15% buy)

p1 <- ggplot(conv, aes(revenue, n, fill = revenue)) +
  geom_col(show.legend = FALSE) +
  geom_text(aes(label = paste0(pct, "%")), vjust = -0.4) +
  labs(title = "Sessions that ended in a purchase", x = NULL, y = "Sessions") +
  theme_minimal()
ggsave("plots/01_conversion.png", p1, width = 5, height = 4, dpi = 150)

# 3.2 conversion rate by category
conv_by <- function(var) {
  df %>% group_by({{ var }}) %>%
    summarise(sessions = n(), conversion = mean(revenue == "Yes"), .groups = "drop") %>%
    arrange(desc(conversion))
}
print(conv_by(visitor_type))
print(conv_by(month))
print(conv_by(weekend))
print(conv_by(traffic_type))
print(conv_by(has_page_value))

p2 <- conv_by(month) %>%
  ggplot(aes(month, conversion)) +
  geom_col(fill = "steelblue") +
  scale_y_continuous(labels = scales::percent) +
  labs(title = "Conversion rate by month", x = NULL, y = NULL) + theme_minimal()
ggsave("plots/02_conversion_by_month.png", p2, width = 6, height = 4, dpi = 150)

p3 <- conv_by(visitor_type) %>%
  ggplot(aes(reorder(visitor_type, conversion), conversion)) +
  geom_col(fill = "darkorange") + coord_flip() +
  scale_y_continuous(labels = scales::percent) +
  labs(title = "Conversion rate by visitor type", x = NULL, y = NULL) + theme_minimal()
ggsave("plots/03_conversion_by_visitor.png", p3, width = 6, height = 3.5, dpi = 150)

# 3.3 numeric features vs. purchase (log scale because of heavy skew)
p4 <- df %>%
  select(revenue, page_values, product_related_duration, bounce_rates, exit_rates) %>%
  pivot_longer(-revenue) %>%
  ggplot(aes(revenue, value + 0.001, fill = revenue)) +
  geom_boxplot(show.legend = FALSE, outlier.alpha = .2) +
  scale_y_log10() + facet_wrap(~name, scales = "free_y") +
  labs(title = "Key numeric features by purchase outcome (log scale)", x = NULL, y = NULL) +
  theme_minimal()
ggsave("plots/04_boxplots.png", p4, width = 8, height = 5, dpi = 150)

# 3.4 correlation matrix
png("plots/05_correlation.png", width = 900, height = 900, res = 130)
df %>% select(where(is.numeric)) %>% cor() %>%
  corrplot(method = "color", type = "upper", tl.cex = .7, addCoef.col = "black", number.cex = .5)
dev.off()

# ---------------------------------------------------------------------
# 4. STATISTICAL TESTS
# ---------------------------------------------------------------------
# Categorical vs revenue -> chi-square
for (v in c("visitor_type", "month", "weekend", "traffic_type")) {
  tab <- table(df[[v]], df$revenue)
  cat("\n---", v, "---\n")
  print(chisq.test(tab))
}

# Numeric vs revenue -> Wilcoxon (data is skewed, so non-parametric)
for (v in c("page_values", "product_related_duration", "bounce_rates", "exit_rates", "total_pages")) {
  cat("\n---", v, "---\n")
  print(wilcox.test(df[[v]] ~ df$revenue))
}

# ---------------------------------------------------------------------
# 5. PREDICTIVE MODELS
# ---------------------------------------------------------------------
set.seed(42)
model_df <- df %>%
  select(-quarter, -has_page_value, -total_pages, -total_duration) %>%
  mutate(
    month = factor(as.character(month)),   # un-order the factor for modelling
    # merge rare levels (e.g. traffic_type 12 appears once) so test never has unseen levels
    across(c(traffic_type, browser, operating_systems, region),
           ~ fct_lump_min(.x, min = 100, other_level = "Other"))
  )

idx   <- createDataPartition(model_df$revenue, p = 0.8, list = FALSE)
train <- model_df[idx, ]
test  <- model_df[-idx, ]

# 5.1 Logistic regression
logit <- glm(revenue ~ ., data = train, family = binomial)
p_logit <- predict(logit, test, type = "response")
cls_logit <- factor(ifelse(p_logit > 0.5, "Yes", "No"), levels = c("No", "Yes"))
cat("\n=== Logistic regression ===\n")
print(confusionMatrix(cls_logit, test$revenue, positive = "Yes"))
cat("AUC:", auc(roc(test$revenue, p_logit)), "\n")

# 5.2 Random forest
rf <- randomForest(revenue ~ ., data = train, ntree = 300, importance = TRUE)
p_rf   <- predict(rf, test, type = "prob")[, "Yes"]
cls_rf <- predict(rf, test)
cat("\n=== Random forest ===\n")
print(confusionMatrix(cls_rf, test$revenue, positive = "Yes"))
cat("AUC:", auc(roc(test$revenue, p_rf)), "\n")

png("plots/06_feature_importance.png", width = 900, height = 700, res = 130)
varImpPlot(rf, main = "Random forest - feature importance")
dev.off()

# 5.3 ROC comparison
png("plots/07_roc.png", width = 700, height = 600, res = 130)
plot(roc(test$revenue, p_rf), col = "forestgreen", main = "ROC curves")
plot(roc(test$revenue, p_logit), col = "firebrick", add = TRUE)
legend("bottomright", c("Random forest", "Logistic"), col = c("forestgreen", "firebrick"), lwd = 2)
dev.off()

cat("\nDone. Clean data -> online_shoppers_clean.csv | plots -> ./plots/\n")