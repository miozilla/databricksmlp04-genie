# Databricks notebook source
# MAGIC %md
# MAGIC <div style="text-align: center; line-height: 0; padding-top: 9px;">
# MAGIC   <img
# MAGIC     src="https://databricks.com/wp-content/uploads/2018/03/db-academy-rgb-1200px.png"
# MAGIC     alt="Databricks Learning"
# MAGIC   >
# MAGIC </div>

# COMMAND ----------

# MAGIC %md
# MAGIC # Demo - Genie Code for ML
# MAGIC
# MAGIC ## Overview
# MAGIC In this demo, we will explore how **Databricks Genie Code (Agent Mode)** can help automate common data science workflows in Databricks, including data exploration, feature preparation, model training, evaluation, and **MLflow** tracking.
# MAGIC
# MAGIC Unlike AutoML, which automatically trains and selects models using a predefined workflow, **Agent Mode allows you to guide the workflow using natural language prompts**, while still keeping full transparency into the code that is generated and executed.
# MAGIC
# MAGIC ## Learning Objectives
# MAGIC By the end of this demo, you will be able to:
# MAGIC - **Use Databricks Genie Code (Agent Mode) to build ML workflows**: generate code for an end-to-end experimentation workflow using natural language prompts, and execute multi-step tasks such as EDA, training, evaluation, and tracking
# MAGIC - **Train baseline models for different prediction tasks**: classification (predict whether a pine is high quality) and regression (predict the pine quality score)
# MAGIC - **Track and compare results using MLflow Experiments**: view metrics, parameters, and artifacts in the Experiments UI, and identify a baseline "champion" model based on evaluation metrics
# MAGIC - **Register the best model to Unity Catalog** for governance and future deployment

# COMMAND ----------

# DBTITLE 1,REQUIRED - SELECT A COMPUTE ENVIRONMENT
# MAGIC %md-sandbox
# MAGIC ## REQUIRED - SELECT A COMPUTE ENVIRONMENT
# MAGIC
# MAGIC <div style="border-left: 4px solid #f44336; background: #ffebee; padding: 16px 20px; border-radius: 4px; margin: 16px 0;">
# MAGIC <div style="display: flex; align-items: flex-start; gap: 12px;">
# MAGIC <div>
# MAGIC <strong style="color: #c62828; font-size: 1.1em;">Select Compute</strong>
# MAGIC <p style="margin: 8px 0 0 0; color: #333;">Before starting this notebook, select the required compute environment listed below.</p>
# MAGIC <ul style="margin: 12px 0 0 16px; color: #333;">
# MAGIC <li><strong>Serverless Compute, ML Environment Version 5 (ML v5)</strong>: How to select an environment version (<a href="https://docs.databricks.com/aws/en/compute/serverless/dependencies#-select-an-environment-version" style="color: #1976d2; text-decoration: underline;">AWS</a> | <a href="https://learn.microsoft.com/en-us/azure/databricks/compute/serverless/dependencies#-select-an-environment-version" style="color: #1976d2; text-decoration: underline;">Azure</a> | <a href="https://docs.databricks.com/gcp/en/compute/serverless/dependencies#-select-an-environment-version" style="color: #1976d2; text-decoration: underline;">GCP</a>)</li>
# MAGIC </ul>
# MAGIC <p style="margin: 8px 0 0 0; color: #333;"><strong>NOTE:</strong> This notebook was <strong>developed and tested using Serverless compute with the ML v5 environment</strong>. Other compute options may work but are not guaranteed to behave the same or support all features demonstrated.</p>
# MAGIC </div>
# MAGIC </div>
# MAGIC </div>
# MAGIC
# MAGIC To select the **ML v5** environment:
# MAGIC
# MAGIC 1. Click the environment button <img src="../Includes/images/environment.png" style="height: 32px; vertical-align: middle;" alt="Environment panel button in the notebook right sidebar"> on the right sidebar
# MAGIC 2. Open the **Environment version** dropdown
# MAGIC 3. Select **ML v5**
# MAGIC
# MAGIC If you do not see **Serverless** available, contact your workspace administrator.

# COMMAND ----------

# MAGIC %md
# MAGIC ## A. Classroom Setup
# MAGIC
# MAGIC Run the following cell to configure the environment for this lesson.

# COMMAND ----------

# MAGIC %run ../Includes/Classroom-Setup-Agent_mode

# COMMAND ----------

# MAGIC %md
# MAGIC ## B. Introduction to Genie Code for ML

# COMMAND ----------

# MAGIC %md
# MAGIC ### B1. What is Genie Code?
# MAGIC
# MAGIC **Genie Code** is a conversational AI agent embedded in the Databricks UI that helps you build data science workflows by:
# MAGIC
# MAGIC - Understanding your dataset context (tables, schemas, metadata)
# MAGIC - Generating executable notebook code
# MAGIC - Running cells with your approval
# MAGIC - Reading outputs and iteratively fixing errors
# MAGIC - Logging experiments and results
# MAGIC
# MAGIC The old way → “AutoML runs a pipeline for me”
# MAGIC
# MAGIC The new way → “Genie Code writes and runs the pipeline with me - transparently.”

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ### B2. Genie Code Use-Cases
# MAGIC
# MAGIC Where does **Agent Mode** help most?
# MAGIC
# MAGIC <style>
# MAGIC @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
# MAGIC .guc{font-family:'DM Sans','Segoe UI',Arial,sans-serif;max-width:1000px;margin:16px auto;color:#1B3139;display:flex;gap:22px;flex-wrap:wrap;}
# MAGIC .guc *{box-sizing:border-box;}
# MAGIC .guc-card{flex:1 1 380px;min-width:300px;background:#fff;border-radius:16px;border-top:6px solid var(--acc);box-shadow:0 6px 16px rgba(27,49,57,0.09);padding:22px 22px 20px;cursor:pointer;transition:transform .2s ease,box-shadow .2s ease;}
# MAGIC .guc-card:hover{transform:translateY(-4px);box-shadow:0 16px 30px rgba(27,49,57,0.16);}
# MAGIC .guc-head{display:flex;align-items:center;gap:12px;margin-bottom:16px;}
# MAGIC .guc-num{flex:0 0 34px;width:34px;height:34px;border-radius:50%;background:var(--acc);color:#fff;font-size:17px;font-weight:800;display:inline-flex;align-items:center;justify-content:center;}
# MAGIC .guc-head h4{margin:0;font-size:17px;font-weight:800;color:#1B3139;line-height:1.25;}
# MAGIC .guc-qlab,.guc-clab{font-size:11px;font-weight:800;letter-spacing:.7px;text-transform:uppercase;color:#5A6F77;margin-bottom:7px;}
# MAGIC .guc-clab{margin-top:18px;}
# MAGIC .guc-quote{background:var(--tint);border-left:4px solid var(--acc);border-radius:8px;padding:12px 14px;font-size:15px;font-style:italic;font-weight:600;color:var(--acc);line-height:1.4;}
# MAGIC .guc-list{list-style:none;margin:0;padding:0;}
# MAGIC .guc-list li{position:relative;padding-left:26px;font-size:14px;color:#1B3139;line-height:1.4;margin-bottom:10px;}
# MAGIC .guc-list li:last-child{margin-bottom:0;}
# MAGIC .guc-list li::before{content:'';position:absolute;left:0;top:2px;width:17px;height:17px;border-radius:50%;background:var(--acc);}
# MAGIC .guc-list li::after{content:'';position:absolute;left:5px;top:6px;width:4px;height:7px;border:solid #fff;border-width:0 2px 2px 0;transform:rotate(45deg);}
# MAGIC </style>
# MAGIC <div class="guc"><div class="guc-card" style="--acc:#4299E0;--tint:rgba(66,153,224,0.10);"><div class="guc-head"><span class="guc-num">1</span><h4>Quickly verify the predictive power of a dataset</h4></div><div class="guc-qlab">Question</div><div class="guc-quote">&ldquo;Can this dataset be used to predict customer churn?&rdquo;</div><div class="guc-clab">Genie Code can</div><ul class="guc-list"><li>Explore the data</li><li>Generate features</li><li>Train a baseline model</li><li>Show evaluation metrics</li></ul></div><div class="guc-card" style="--acc:#00A972;--tint:rgba(0,169,114,0.10);"><div class="guc-head"><span class="guc-num">2</span><h4>Get a baseline model to guide project direction</h4></div><div class="guc-qlab">Question</div><div class="guc-quote">&ldquo;What baseline should I start with, and what benchmark should I aim to beat?&rdquo;</div><div class="guc-clab">Genie Code can</div><ul class="guc-list"><li>Try multiple algorithms</li><li>Log runs to MLflow</li><li>Compare performance</li><li>Provide a transparent starting point</li></ul></div></div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC <div class="gca"><style>
# MAGIC @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
# MAGIC .gca{font-family:'DM Sans','Segoe UI',Arial,sans-serif;max-width:1080px;margin:16px auto;color:#1B3139;}
# MAGIC .gca *{box-sizing:border-box;}
# MAGIC .gca-hero{background:linear-gradient(135deg,#1B5162 0%,#12414F 100%);border-radius:16px;padding:22px 26px;margin-bottom:22px;box-shadow:0 8px 20px rgba(27,49,57,0.16);}
# MAGIC .gca-hero h3{margin:0;font-size:23px;font-weight:800;color:#fff;letter-spacing:.2px;}
# MAGIC .gca-hero p{margin:7px 0 0;font-size:14.5px;color:#CFE0E5;line-height:1.5;}
# MAGIC .gca-flow{display:flex;align-items:stretch;gap:0;flex-wrap:wrap;justify-content:center;}
# MAGIC .gca-node{flex:1 1 200px;min-width:190px;background:#fff;border-radius:14px;border-top:6px solid var(--acc);box-shadow:0 6px 14px rgba(27,49,57,0.09);padding:20px 16px;text-align:center;}
# MAGIC .gca-node.wide{flex:1.5 1 270px;min-width:250px;}
# MAGIC .gca-nt{font-size:17px;font-weight:800;color:var(--acc);margin-bottom:4px;}
# MAGIC .gca-ns{font-size:13.5px;color:#5A6F77;line-height:1.45;}
# MAGIC .gca-chips{display:flex;gap:8px;justify-content:center;flex-wrap:wrap;margin-top:12px;}
# MAGIC .gca-chips span{background:var(--tint);color:var(--acc);font-size:12.5px;font-weight:700;border-radius:8px;padding:6px 12px;}
# MAGIC .gca-arw{flex:0 0 54px;display:flex;align-items:center;justify-content:center;}
# MAGIC .gca-arw span{width:38px;height:38px;border-radius:50%;background:#EDF1F3;color:#1B5162;display:inline-flex;align-items:center;justify-content:center;font-size:20px;font-weight:800;box-shadow:0 2px 7px rgba(27,49,57,0.12);}
# MAGIC .gca-take{margin-top:22px;display:flex;gap:12px;align-items:flex-start;background:#F8F9FC;border:1px solid #E4E9F2;border-left:5px solid #1B5162;border-radius:12px;padding:16px 18px;box-shadow:0 4px 10px rgba(27,49,57,0.05);}
# MAGIC .gca-take-b{flex:0 0 auto;font-size:12px;font-weight:800;letter-spacing:.5px;text-transform:uppercase;color:#fff;background:#1B5162;border-radius:7px;padding:5px 11px;margin-top:1px;}
# MAGIC .gca-take p{margin:0;font-size:14px;line-height:1.6;color:#1B3139;}
# MAGIC .gca-take b{color:#1B5162;}
# MAGIC </style><div class="gca-hero"><h3>Genie Code Architecture</h3><p>You chat in natural language; the control plane generates code that runs on the compute plane.</p></div><div class="gca-flow"><div class="gca-node" style="--acc:#4299E0;"><div class="gca-nt">Users</div><div class="gca-ns">Chat interface &mdash; ask in natural language</div></div><div class="gca-arw"><span>&rarr;</span></div><div class="gca-node wide" style="--acc:#FF5F46;--tint:rgba(255,95,70,0.10);"><div class="gca-nt">Control Plane</div><div class="gca-ns">generates the code</div><div class="gca-chips"><span>AI Services</span><span>Metadata</span><span>LLM</span></div></div><div class="gca-arw"><span>&rarr;</span></div><div class="gca-node" style="--acc:#00A972;"><div class="gca-nt">Compute Plane</div><div class="gca-ns">Spark Cluster / Runtime &mdash; runs the generated code</div></div></div><div class="gca-take"><span class="gca-take-b">Flow</span><p>Natural-language request &rarr; <b>Control Plane</b> (AI Services + Metadata + LLM) generates code &rarr; <b>Compute Plane</b> runs it on Spark, and results return to the user.</p></div></div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ### B4. Genie Code vs Traditional AutoML
# MAGIC
# MAGIC Both automate model building &mdash; here&#8217;s how their approaches differ.
# MAGIC
# MAGIC <div class="b4"><style>
# MAGIC @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
# MAGIC .b4{font-family:'DM Sans','Segoe UI',Arial,sans-serif;max-width:1000px;margin:16px auto;color:#1B3139;}
# MAGIC .b4 *{box-sizing:border-box;}
# MAGIC .b4-grid{display:flex;gap:0;align-items:stretch;flex-wrap:wrap;justify-content:center;}
# MAGIC .b4-card{flex:1 1 360px;min-width:290px;background:#fff;border-radius:16px;border-top:6px solid var(--acc);box-shadow:0 6px 16px rgba(27,49,57,0.09);padding:22px 22px 20px;cursor:pointer;transition:transform .2s ease,box-shadow .2s ease;}
# MAGIC .b4-card:hover{transform:translateY(-4px);box-shadow:0 16px 30px rgba(27,49,57,0.16);}
# MAGIC .b4-h{display:flex;align-items:center;gap:12px;margin-bottom:16px;}
# MAGIC .b4-badge{flex:0 0 42px;width:42px;height:42px;border-radius:12px;background:var(--tint);color:var(--acc);display:inline-flex;align-items:center;justify-content:center;}
# MAGIC .b4-badge svg{width:24px;height:24px;}
# MAGIC .b4-h .t{font-size:18px;font-weight:800;color:var(--acc);line-height:1.15;}
# MAGIC .b4-h .s{font-size:12px;font-weight:700;color:#5A6F77;letter-spacing:.3px;}
# MAGIC .b4-list{list-style:none;margin:0;padding:0;}
# MAGIC .b4-list li{position:relative;padding-left:28px;font-size:14px;color:#1B3139;line-height:1.45;margin-bottom:11px;}
# MAGIC .b4-list li:last-child{margin-bottom:0;}
# MAGIC .b4-check li::before{content:'';position:absolute;left:0;top:1px;width:18px;height:18px;border-radius:50%;background:var(--acc);}
# MAGIC .b4-check li::after{content:'';position:absolute;left:5px;top:5px;width:4px;height:7px;border:solid #fff;border-width:0 2px 2px 0;transform:rotate(45deg);}
# MAGIC .b4-dot li::before{content:'';position:absolute;left:4px;top:6px;width:8px;height:8px;border-radius:50%;background:var(--acc);}
# MAGIC .b4-vs{flex:0 0 60px;display:flex;align-items:center;justify-content:center;}
# MAGIC .b4-vs span{width:44px;height:44px;border-radius:50%;background:#1B3139;color:#fff;font-size:14px;font-weight:800;letter-spacing:.5px;display:inline-flex;align-items:center;justify-content:center;box-shadow:0 4px 10px rgba(27,49,57,0.22);}
# MAGIC .b4-outcome{display:flex;gap:12px;align-items:center;background:#FFF6F4;border:1px solid #FADAD3;border-left:5px solid #FF5F46;border-radius:12px;padding:15px 18px;margin-top:22px;box-shadow:0 4px 10px rgba(27,49,57,0.06);}
# MAGIC .b4-outcome .lab{flex:0 0 auto;font-size:12px;font-weight:800;letter-spacing:.5px;text-transform:uppercase;color:#fff;background:#FF5F46;border-radius:7px;padding:5px 11px;}
# MAGIC .b4-outcome p{margin:0;font-size:14px;line-height:1.5;color:#1B3139;}
# MAGIC .b4-outcome b{color:#FF5F46;}
# MAGIC </style><div class="b4-grid"><div class="b4-card" style="--acc:#FF5F46;--tint:rgba(255,95,70,0.12);"><div class="b4-h"><span class="b4-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 5h16v11H9l-5 4V5z"/></svg></span><div><div class="t">Genie Code</div><div class="s">Interactive &amp; transparent</div></div></div><ul class="b4-list b4-check"><li>Transparent &mdash; see all generated code</li><li>Conversational &mdash; guide with prompts</li><li>Interactive &mdash; iterate step-by-step</li><li>Educational &mdash; learn from the code</li><li>Editable notebooks</li></ul></div><div class="b4-vs"><span>VS</span></div><div class="b4-card" style="--acc:#618794;--tint:rgba(97,135,148,0.14);"><div class="b4-h"><span class="b4-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="3.2"/><path d="M12 2.5v3M12 18.5v3M2.5 12h3M18.5 12h3M5.2 5.2l2.1 2.1M16.7 16.7l2.1 2.1M18.8 5.2l-2.1 2.1M7.3 16.7l-2.1 2.1"/></svg></span><div><div class="t">Traditional AutoML</div><div class="s">Wizard-driven pipeline</div></div></div><ul class="b4-list b4-dot"><li>Wizard-based pipeline</li><li>Configuration-driven</li><li>Batch-style execution</li><li>Results-focused</li><li>Less focus on code understanding</li></ul></div></div><div class="b4-outcome"><span class="lab">Outcome</span><p><b>Genie Code</b> keeps the automation, but adds <b>control</b> and <b>learning</b>.</p></div></div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC <div style="border-left: 4px solid #f44336; background: #ffebee; padding: 16px 20px; border-radius: 4px; margin: 16px 0;">
# MAGIC <div style="display: flex; align-items: flex-start; gap: 12px;">
# MAGIC <div>
# MAGIC <strong style="color: #c62828; font-size: 1.1em;">Warning</strong>
# MAGIC <p style="margin: 8px 0 0 0; color: #333;">Genie Code can generate and execute code in your notebook (with your permission). While it has guardrails to prevent dangerous actions, you should only use it with code and data you trust.</p>
# MAGIC </div>
# MAGIC </div>
# MAGIC </div>

# COMMAND ----------

# MAGIC %md
# MAGIC ### B5. Understanding Databricks Genie Code (Agent Mode)
# MAGIC
# MAGIC Databricks Genie Code is an AI-powered assistant embedded into the Databricks workspace. It can help you write code, understand data, debug errors, and explain results.
# MAGIC
# MAGIC **Agent Mode** is a specialized feature that enables the Assistant to perform multi-step data science tasks such as:
# MAGIC
# MAGIC - Understanding the dataset and generating an approach
# MAGIC - Building features for ML workflows
# MAGIC - Training one or more models
# MAGIC - Evaluating models using common metrics
# MAGIC - Logging runs and artifacts to **MLflow**
# MAGIC - Helping identify a baseline "champion" model
# MAGIC
# MAGIC Agent Mode is especially useful when you want an AutoML-like experience, but with:
# MAGIC
# MAGIC - **More control** over the workflow
# MAGIC - **More transparency** into the generated code
# MAGIC - The ability to customize the workflow using natural language

# COMMAND ----------

# MAGIC %md
# MAGIC ### B6. How to Access Agent Mode
# MAGIC
# MAGIC To use Agent Mode in Databricks:
# MAGIC
# MAGIC 1. Open the **Genie Code** panel on the right side of the notebook.
# MAGIC
# MAGIC    <img src="../Includes/images/03_Genie_code_intro.png"
# MAGIC         alt="The Genie Code panel in the notebook"
# MAGIC         title="The Genie Code panel in the notebook"
# MAGIC         width="300"/>
# MAGIC
# MAGIC 2. You will see the **Genie Code** panel like this- 
# MAGIC
# MAGIC    <p align="center">
# MAGIC      <img src="../Includes/images/genie_code_chat.png"
# MAGIC           alt="The Agent option in the Genie Code mode drop-down"
# MAGIC           title="The Agent option in the Genie Code mode drop-down"
# MAGIC           width="600"/>
# MAGIC    </p>
# MAGIC
# MAGIC 3. Use prompts like:
# MAGIC    - "Analyze the dataset and suggest features"
# MAGIC    - "Train baseline classification models and log to MLflow"
# MAGIC    - "Pick the best run based on F1-score"
# MAGIC
# MAGIC **Genie Code** generates executable code directly in the notebook context, which you can run, inspect, and modify.

# COMMAND ----------

# DBTITLE 1,EDA & Feature Analysis Summary
# MAGIC %md
# MAGIC ### EDA & Feature Analysis — pine Quality (`learn_get_started_ml_mior.default.pine_quality_table`)
# MAGIC
# MAGIC **Dataset**: 1,144 red pines, 11 physicochemical measurements, target `quality` (3–8). No missing values; 113 duplicate measurement rows.
# MAGIC
# MAGIC **Key findings**
# MAGIC - `quality` is imbalanced: 83% of pines score 5–6; only 17 pines score 3–4 or 8.
# MAGIC - Strongest drivers (correlation and Random Forest importance agree): **alcohol** (+0.47), **volatile_acidity** (−0.39), **sulphates** (+0.28), **citric_acid** (+0.23).
# MAGIC - Multicollinearity: `pH`↔`fixed_acidity` (0.68), `density`↔`fixed_acidity` (0.67) — drop redundant columns or use regularized models.
# MAGIC - Baseline Random Forest on raw features: ~0.48 5-fold accuracy — multi-class quality is hard; framing as good/bad (binarized) classification is usually more predictive.
# MAGIC
# MAGIC **Suggested feature set**: `alcohol`, `volatile_acidity`, `sulphates`, `citric_acid`, `total_sulfur_dioxide` (drop `residual_sugar`, `free_sulfur_dioxide`, `pH`, `density` or keep only one of the collinear pairs).
# MAGIC
# MAGIC **Engineered features to try**: `total_acidity` = fixed + volatile + citric; `bound_sulfur_dioxide` = total − free; `alcohol × sulphates`; `volatile_acidity / citric_acid`; a binarized target `is_good` (quality ≥ 7).

# COMMAND ----------

# DBTITLE 1,EDA: profiling, target balance, correlations
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

pdf = spark.table("learn_get_started_ml_mior.default.pine_quality_table").toPandas()
features = [c for c in pdf.columns if c not in ("pine_id", "quality")]

# --- Data quality ---
print(f"Rows: {len(pdf)} | Missing values: {pdf[features].isna().sum().sum()} | "
      f"Duplicate measurement rows: {pdf.duplicated(subset=features).sum()}")
print("\nQuality distribution:")
print(pdf["quality"].value_counts().sort_index().to_string())

# --- Correlation with quality ---
corr = pdf[features + ["quality"]].corr()["quality"].drop("quality").sort_values(key=abs, ascending=False)
print("\nCorrelation with quality:")
print(corr.round(3).to_string())

# --- Multicollinearity check ---
cm = pdf[features].corr().abs().values
np.fill_diagonal(cm, 0)
pairs = [(features[a], features[b], round(cm[a, b], 3))
         for a, b in np.dstack(np.unravel_index(np.argsort(cm.ravel())[::-1][:4], cm.shape))[0][:2]]
print("\nMost collinear feature pairs:", pairs)

# COMMAND ----------

# DBTITLE 1,Feature importance via Random Forest
# --- Feature importance via Random Forest (cross-validated) ---
X, y = pdf[features], pdf["quality"]
rf = RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced")
cv_scores = cross_val_score(rf, X, y, cv=5, scoring="accuracy")
rf.fit(X, y)

importance = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)
print(f"5-fold CV accuracy: {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")
print("\nRandom Forest feature importance:")
print(importance.round(3).to_string())

# COMMAND ----------

# MAGIC %md
# MAGIC ### B7. Best Practices for Agent Mode Prompts
# MAGIC
# MAGIC To get reliable and repeatable results from Agent Mode, write prompts that clearly specify:
# MAGIC
# MAGIC - **Dataset name**
# MAGIC - **Target column**
# MAGIC - **Task type** (classification or regression)
# MAGIC - **Columns to exclude** (such as identifiers)
# MAGIC - **Train/test split instructions**
# MAGIC - **Evaluation metrics**
# MAGIC - **Where to log results** (MLflow experiment name)
# MAGIC
# MAGIC **Example:**
# MAGIC > "Train a classification model using `pine_quality_table`. Create label `is_high_quality`.
# MAGIC > Exclude `pine_id`. Split train/test with seed 42.
# MAGIC > Evaluate using F1-score and ROC-AUC. Log runs to MLflow."

# COMMAND ----------

# DBTITLE 1,Classification Setup — is_high_quality
# MAGIC %md
# MAGIC ### Binary Classification — `is_high_quality` (quality ≥ 7)
# MAGIC
# MAGIC - **Features**: all 11 physicochemical columns from `pine_quality_table` (`pine_id` and `quality` excluded from inputs)
# MAGIC - **Label**: `is_high_quality` = 1 if `quality ≥ 7` else 0 — the minority class is ~13% of rows, so we use a **stratified** split and `class_weight="balanced"`
# MAGIC - **Split**: 80/20 train/test, `random_state=42`
# MAGIC - **Model**: `RandomForestClassifier` inside an sklearn `Pipeline` (preprocessing travels with the logged model)
# MAGIC - **Metrics**: F1-score and ROC-AUC on the held-out test set, logged to MLflow along with the model (with signature + input example)

# COMMAND ----------

# DBTITLE 1,Train, evaluate, and log RF classifier
import mlflow
import mlflow.sklearn
import pandas as pd
import matplotlib.pyplot as plt
from mlflow.models import infer_signature
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score, ConfusionMatrixDisplay

SEED = 42

# --- Prepare data: label from quality, exclude pine_id and quality from features ---
pdf = spark.table("learn_get_started_ml_mior.default.pine_quality_table").toPandas()
features = [c for c in pdf.columns if c not in ("pine_id", "quality")]
pdf["is_high_quality"] = (pdf["quality"] >= 7).astype(int)

X, y = pdf[features], pdf["is_high_quality"]
print(f"Class balance: {y.sum()} high-quality pines ({y.mean():.1%}) out of {len(y)}")

# --- Stratified 80/20 split, seed 42 ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED
)

# --- Model pipeline (scaling travels inside the logged artifact) ---
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("rf", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED)),
])

with mlflow.start_run(run_name="rf_pine_is_high_quality") as run:
    mlflow.log_params({
        "model": "RandomForestClassifier",
        "n_estimators": 300,
        "class_weight": "balanced",
        "test_size": 0.2,
        "random_state": SEED,
        "label_rule": "quality >= 7",
        "n_features": len(features),
    })

    # Train and evaluate on the held-out test set
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    mlflow.log_metrics({
        "f1_score": f1,
        "roc_auc": roc_auc,
        "n_train": len(X_train),
        "n_test": len(X_test),
    })

    # Confusion matrix logged as an artifact
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax)
    ax.set_title(f"RF — is_high_quality (F1={f1:.3f}, ROC-AUC={roc_auc:.3f})")
    mlflow.log_figure(fig, "confusion_matrix.png")
    plt.show()

    # Refit on all rows and log the deployable pipeline (signature + input example)
    pipeline.fit(X, y)
    sig_input = X.head(100)
    signature = infer_signature(sig_input, pipeline.predict(sig_input))
    model_info = mlflow.sklearn.log_model(
        pipeline, name="model", signature=signature, input_example=X.head(3)
    )

    print(f"Test F1-score: {f1:.3f}")
    print(f"Test ROC-AUC: {roc_auc:.3f}")
    print(f"MLflow run ID: {run.info.run_id}")
    print(f"Model URI: {model_info.model_uri}")

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ### B8. Important Considerations
# MAGIC
# MAGIC <div style="border-left: 4px solid #f44336; background: #ffebee; padding: 16px 20px; border-radius: 4px; margin: 16px 0;">
# MAGIC <div style="display: flex; align-items: flex-start; gap: 12px;">
# MAGIC <div>
# MAGIC <strong style="color: #c62828; font-size: 1.1em;">Always Review Generated Code</strong>
# MAGIC <p style="margin: 8px 0 0 0; color: #333;">Agent Mode can accelerate development, but you remain responsible for reviewing the generated code and verifying correctness before running it.</p>
# MAGIC </div>
# MAGIC </div>
# MAGIC </div>
# MAGIC
# MAGIC <div style="border-left: 4px solid #1976d2; background: #e3f2fd; padding: 16px 20px; border-radius: 4px; margin: 16px 0;">
# MAGIC <div style="display: flex; align-items: flex-start; gap: 12px;">
# MAGIC <div>
# MAGIC <strong style="color: #0d47a1; font-size: 1.1em;">Troubleshooting the Genie Code Panel</strong>
# MAGIC <p style="margin: 8px 0 0 0; color: #333;">If you do not see the Genie Code panel, try the following:</p>
# MAGIC <ul style="margin: 8px 0 0 18px; color: #333;">
# MAGIC <li>Confirm you are using a supported Databricks Runtime version</li>
# MAGIC <li>Ensure Databricks Genie Code is enabled in your workspace</li>
# MAGIC <li>Refresh your browser or reopen the notebook</li>
# MAGIC </ul>
# MAGIC </div>
# MAGIC </div>
# MAGIC </div>

# COMMAND ----------

# MAGIC %md
# MAGIC ## C. Comprehensive Exploratory Data Analysis
# MAGIC
# MAGIC Genie Code can perform sophisticated EDA tasks through natural language instructions. This section guides you through comprehensive data exploration.

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ### C1. Statistical Analysis and Data Profiling
# MAGIC
# MAGIC Use Genie Code to generate comprehensive statistical summaries and identify data quality issues.
# MAGIC
# MAGIC 1. Select this cell to ensure any code cells Genie Code generates will be placed immediately below this cell.
# MAGIC 2. Click the **Copy** button below and paste the prompt into Genie Code's input box.
# MAGIC
# MAGIC <div class="code-block-light" data-language="text">
# MAGIC Perform comprehensive EDA on @pine_quality_table. I want to understand column statistics, data distributions, missing values, and potential data quality issues. Think like a data scientist and provide insights.
# MAGIC
# MAGIC Place any generated cells immediately below the currently selected cell.
# MAGIC </div>
# MAGIC
# MAGIC 3. Genie Code will propose one or more code blocks to run.
# MAGIC     - When prompted, click **Allow** to let Genie Code execute the code.
# MAGIC     - You may see the approval buttons like **Allow** / **Decline** (as shown in the screenshot).
# MAGIC
# MAGIC     ![Genie Code asking for approval to run a generated cell](../Includes/images/03_running_cell.png "Genie Code asking for approval to run a generated cell")
# MAGIC
# MAGIC     - If you see the dropdown that says **Ask every time**, you can keep it as-is (recommended for learners), or change it based on your preference.
# MAGIC 4. Review the generated code in the notebook cells and run/modify it if needed.
# MAGIC
# MAGIC **Note:** The suggested code will print its output in the next cell after this one.
# MAGIC
# MAGIC <style id="code-block-light-css">
# MAGIC .code-block-light {
# MAGIC     position: relative;
# MAGIC     margin: 16px 0;
# MAGIC     background: #f8f9fa;
# MAGIC     border: 1px solid #dee2e6;
# MAGIC     border-radius: 8px;
# MAGIC     padding: 16px 20px;
# MAGIC     padding-right: 80px;
# MAGIC     font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
# MAGIC     font-size: 0.95em;
# MAGIC     line-height: 1.5;
# MAGIC     color: #333;
# MAGIC     white-space: pre-wrap;
# MAGIC }
# MAGIC </style>
# MAGIC
# MAGIC <script>
# MAGIC (function(){
# MAGIC document.querySelectorAll('.code-block-light').forEach(function(block) {
# MAGIC     if (block.getAttribute('data-processed')) return;
# MAGIC     block.setAttribute('data-processed', 'true');
# MAGIC     var code = block.textContent.trim();
# MAGIC     var btn = document.createElement('button');
# MAGIC     btn.textContent = 'Copy';
# MAGIC     btn.style.cssText = 'position:absolute;top:8px;right:8px;padding:4px 12px;font-size:12px;background:#fff;color:#333;border:1px solid #dee2e6;border-radius:4px;cursor:pointer;font-weight:600;';
# MAGIC     btn.onmouseover = function(){ this.style.background='#e9ecef'; };
# MAGIC     btn.onmouseout = function(){ this.style.background='#fff'; };
# MAGIC     btn.onclick = function() {
# MAGIC         var t = document.createElement('textarea');
# MAGIC         t.value = code;
# MAGIC         document.body.appendChild(t);
# MAGIC         t.select();
# MAGIC         document.execCommand('copy');
# MAGIC         document.body.removeChild(t);
# MAGIC         this.textContent = 'Copied!';
# MAGIC         var b = this;
# MAGIC         setTimeout(function(){ b.textContent='Copy'; },2000);
# MAGIC     };
# MAGIC     block.style.position = 'relative';
# MAGIC     block.insertBefore(btn, block.firstChild);
# MAGIC });
# MAGIC })();
# MAGIC </script>

# COMMAND ----------

# DBTITLE 1,EDA Overview
# MAGIC %md
# MAGIC ### C1 Results — Comprehensive EDA: `learn_get_started_ml_mior.default.pine_quality_table`
# MAGIC
# MAGIC 1. **Profiling & data quality** — schema, column statistics, missing values, duplicates, target distribution
# MAGIC 2. **Distributions** — histograms of all numeric features + quality class frequencies
# MAGIC 3. **Correlations** — feature-to-feature heatmap and feature-to-quality correlations
# MAGIC
# MAGIC Insights are summarized in the markdown cell at the end.

# COMMAND ----------

# DBTITLE 1,EDA: profiling and data quality
import pandas as pd
import numpy as np

# --- Load and profile ---
pdf = spark.table("learn_get_started_ml_mior.default.pine_quality_table").toPandas()
features = [c for c in pdf.columns if c not in ("pine_id", "quality")]

print(f"Shape: {pdf.shape[0]} rows x {pdf.shape[1]} columns")
print("\nFeature types:")
print(pd.DataFrame({"column": features, "type": ["numeric float"] * len(features)}).to_string(index=False))

# --- Missing values ---
missing = pdf.isna().sum()
print(f"\nMissing values: {missing.sum()} total")

# --- Duplicates ---
dupes = pdf.duplicated(subset=features).sum()
print(f"Duplicate measurement rows (ignoring pine_id): {dupes}")

# --- Column statistics ---
print("\nColumn statistics:")
print(pdf[features].describe().T.round(3).to_string())

# --- Target distribution ---
print("\nQuality class frequencies:")
print(pdf["quality"].value_counts().sort_index().to_string())

# COMMAND ----------

# DBTITLE 1,EDA: distributions and target balance
import matplotlib.pyplot as plt

# --- Feature distributions ---
fig, axes = plt.subplots(3, 4, figsize=(16, 10))
for ax, col in zip(axes.flat, features):
    ax.hist(pdf[col], bins=30, color="#1B5162", edgecolor="white")
    ax.set_title(col, fontsize=10)
    ax.tick_params(labelsize=8)
for ax in axes.flat[len(features):]:
    ax.axis("off")
fig.suptitle("Feature Distributions — pine Quality", fontsize=13)
fig.tight_layout()
plt.show()

# --- Target distribution ---
fig, ax = plt.subplots(figsize=(6, 3.5))
quality_counts = pdf["quality"].value_counts().sort_index()
ax.bar(quality_counts.index, quality_counts.values, color="#9E2B25", edgecolor="white")
ax.set_xlabel("quality")
ax.set_ylabel("count")
ax.set_title("Quality Class Frequencies")
plt.show()

# COMMAND ----------

# DBTITLE 1,EDA: correlation heatmap and target correlations
# --- Correlation heatmap ---
import seaborn as sns

fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(pdf[features + ["quality"]].corr(), annot=True, fmt=".2f",
            cmap="RdBu_r", center=0, ax=ax, annot_kws={"size": 7})
ax.set_title("Correlation Matrix — Features and Quality")
plt.tight_layout()
plt.show()

# --- Feature-to-quality correlations, ranked ---
corr_quality = (pdf[features + ["quality"]].corr()["quality"]
                .drop("quality").sort_values(key=abs, ascending=False))
print("Correlation with quality (ranked by |corr|):")
print(corr_quality.round(3).to_string())

# COMMAND ----------

# DBTITLE 1,EDA Insights
# MAGIC %md
# MAGIC #### EDA Insights — pine Quality
# MAGIC
# MAGIC - **Data quality is clean**: no missing values anywhere; 113 rows share identical measurements with another pine (likely repeated lab samples, not errors — consider dropping exact duplicates for modeling).
# MAGIC - **Target is imbalanced and ordinal**: 83% of pines score 5–6; extreme scores (3, 4, 8) have ≤37 pines each. This makes raw multi-class prediction hard — binarize (e.g., `quality ≥ 7`) or use ordinal-aware evaluation.
# MAGIC - **Skewed features**: `residual_sugar`, `chlorides`, and `sulphates` are right-skewed with long tails (max values ~7–8x the median) — tree models handle this natively; linear models benefit from log or RobustScaler preprocessing.
# MAGIC - **Quality drivers**: higher `alcohol` (+0.47) and `sulphates` (+0.28), lower `volatile_acidity` (−0.39) — volatile acidity is the classic “vinegar” fault, so the sign makes domain sense.
# MAGIC - **Multicollinearity**: `fixed_acidity`↔`pH` (−0.68), `density`↔`fixed_acidity` (+0.67), `density`↔`alcohol` (−0.47). For interpretable linear models keep one per pair; `density` is largely explained by `alcohol` + `residual_sugar`.
# MAGIC - **Weak features**: `residual_sugar` (+0.01) and `free_sulfur_dioxide` (−0.02) show almost no relationship with quality — candidate drops for a leaner feature set.

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ### C2. Data Visualization and Pattern Discovery
# MAGIC
# MAGIC Leverage Genie Code's visualization capabilities to uncover patterns and relationships in your data.
# MAGIC
# MAGIC Use the same process as above to execute the next prompt:
# MAGIC
# MAGIC 1. Select this cell to ensure any code cells Genie Code generates will be placed immediately below this cell.
# MAGIC 2. Click the **Copy** button below and paste the prompt into Genie Code's input box.
# MAGIC
# MAGIC <div class="code-block-light" data-language="text">
# MAGIC Generate correlation analysis and heatmaps to identify relationships between numeric columns.
# MAGIC
# MAGIC Place any generated cells immediately below the currently selected cell.
# MAGIC </div>
# MAGIC
# MAGIC <style id="code-block-light-css">
# MAGIC .code-block-light {
# MAGIC     position: relative;
# MAGIC     margin: 16px 0;
# MAGIC     background: #f8f9fa;
# MAGIC     border: 1px solid #dee2e6;
# MAGIC     border-radius: 8px;
# MAGIC     padding: 16px 20px;
# MAGIC     padding-right: 80px;
# MAGIC     font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
# MAGIC     font-size: 0.95em;
# MAGIC     line-height: 1.5;
# MAGIC     color: #333;
# MAGIC     white-space: pre-wrap;
# MAGIC }
# MAGIC </style>
# MAGIC
# MAGIC <script>
# MAGIC (function(){
# MAGIC document.querySelectorAll('.code-block-light').forEach(function(block) {
# MAGIC     if (block.getAttribute('data-processed')) return;
# MAGIC     block.setAttribute('data-processed', 'true');
# MAGIC     var code = block.textContent.trim();
# MAGIC     var btn = document.createElement('button');
# MAGIC     btn.textContent = 'Copy';
# MAGIC     btn.style.cssText = 'position:absolute;top:8px;right:8px;padding:4px 12px;font-size:12px;background:#fff;color:#333;border:1px solid #dee2e6;border-radius:4px;cursor:pointer;font-weight:600;';
# MAGIC     btn.onmouseover = function(){ this.style.background='#e9ecef'; };
# MAGIC     btn.onmouseout = function(){ this.style.background='#fff'; };
# MAGIC     btn.onclick = function() {
# MAGIC         var t = document.createElement('textarea');
# MAGIC         t.value = code;
# MAGIC         document.body.appendChild(t);
# MAGIC         t.select();
# MAGIC         document.execCommand('copy');
# MAGIC         document.body.removeChild(t);
# MAGIC         this.textContent = 'Copied!';
# MAGIC         var b = this;
# MAGIC         setTimeout(function(){ b.textContent='Copy'; },2000);
# MAGIC     };
# MAGIC     block.style.position = 'relative';
# MAGIC     block.insertBefore(btn, block.firstChild);
# MAGIC });
# MAGIC })();
# MAGIC </script>

# COMMAND ----------

# DBTITLE 1,C2 Correlation Overview
# MAGIC %md
# MAGIC ### C2 Results — Correlation Analysis & Heatmaps
# MAGIC
# MAGIC Full annotated correlation heatmap over all numeric columns, plus a ranked list of the strongest pairwise relationships and a scatter view of the two strongest feature-vs-quality relationships.

# COMMAND ----------

# DBTITLE 1,Correlation heatmap and ranked relationships
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

pdf = spark.table("learn_get_started_ml_mior.default.pine_quality_table").toPandas()
num_cols = [c for c in pdf.columns if c != "pine_id"]
corr = pdf[num_cols].corr()

# --- Annotated heatmap over all numeric columns ---
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            square=True, ax=ax, annot_kws={"size": 8})
ax.set_title("Correlation Heatmap — pine Quality Numeric Columns")
plt.tight_layout()
plt.show()

# --- Ranked strongest pairwise relationships (feature x feature) ---
feat_names = [c for c in num_cols if c != "quality"]
cm = corr.loc[feat_names, feat_names].values
np.fill_diagonal(cm, 0)
top_idx = np.dstack(np.unravel_index(np.argsort(np.abs(cm).ravel())[::-1][:6], cm.shape))[0]
print("Strongest feature-feature relationships:")
seen = set()
for a, b in top_idx:
    if (b, a) in seen or (a, b) in seen:
        continue
    seen.add((a, b))
    print(f"  {feat_names[a]} & {feat_names[b]}: {cm[a, b]:+.2f}")

# --- Scatter of the two strongest quality relationships ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, col in zip(axes, ["alcohol", "volatile_acidity"]):
    ax.scatter(pdf[col], pdf["quality"], alpha=0.15, color="#1B5162", s=25)
    bins = pd.cut(pdf[col], 20)
    trend = pdf.groupby(bins, observed=True).agg(x=(col, "mean"), q=("quality", "mean"))
    ax.plot(trend["x"], trend["q"], color="#9E2B25", lw=2.5, label="mean quality")
    ax.set_xlabel(col)
    ax.set_ylabel("quality")
    ax.legend()
fig.suptitle("Quality vs. Strongest Drivers")
plt.tight_layout()
plt.show()

# COMMAND ----------

# DBTITLE 1,Correlation Insights
# MAGIC %md
# MAGIC #### Correlation Insights
# MAGIC
# MAGIC - **Strongest feature–feature relationships**: `fixed_acidity`↔`pH` (−0.68), `density`↔`fixed_acidity` (+0.67), `citric_acid`↔`fixed_acidity` (+0.67) — acid chemistry clusters together (pH is the inverse of acidity), and density tracks dissolved compounds.
# MAGIC - **Strongest feature–quality relationships**: `alcohol` (+0.47, positive) and `volatile_acidity` (−0.39, negative) — visible in the binned trend lines.
# MAGIC - **Near-zero with quality**: `residual_sugar`, `free_sulfur_dioxide`, `pH` — little standalone signal.
# MAGIC - **Modeling implication**: for linear models, drop or combine one of each collinear cluster (e.g. keep `fixed_acidity` and drop `pH`+`citric_acid`, or vice versa); tree ensembles are robust to this redundancy.

# COMMAND ----------

# MAGIC %md
# MAGIC ## D. Machine Learning Model Development
# MAGIC
# MAGIC Now we'll use Genie Code to build and evaluate machine learning models based on our exploratory analysis.

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ### D1. Data Preparation and Feature Engineering
# MAGIC
# MAGIC Use Genie Code to prepare your data for machine learning, including feature engineering and data preprocessing.
# MAGIC
# MAGIC Use the same process as above to execute the next prompt:
# MAGIC
# MAGIC 1. Select this cell to ensure any code cells Genie Code generates will be placed immediately below this cell.
# MAGIC 2. Click the **Copy** button below and paste the prompt into Genie Code's input box.
# MAGIC
# MAGIC <div class="code-block-light" data-language="text">
# MAGIC Identify which features most influence pine quality, guiding process improvements and ingredient selection.
# MAGIC
# MAGIC Place any generated cells immediately below the currently selected cell.
# MAGIC </div>
# MAGIC
# MAGIC <style id="code-block-light-css">
# MAGIC .code-block-light {
# MAGIC     position: relative;
# MAGIC     margin: 16px 0;
# MAGIC     background: #f8f9fa;
# MAGIC     border: 1px solid #dee2e6;
# MAGIC     border-radius: 8px;
# MAGIC     padding: 16px 20px;
# MAGIC     padding-right: 80px;
# MAGIC     font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
# MAGIC     font-size: 0.95em;
# MAGIC     line-height: 1.5;
# MAGIC     color: #333;
# MAGIC     white-space: pre-wrap;
# MAGIC }
# MAGIC </style>
# MAGIC
# MAGIC <script>
# MAGIC (function(){
# MAGIC document.querySelectorAll('.code-block-light').forEach(function(block) {
# MAGIC     if (block.getAttribute('data-processed')) return;
# MAGIC     block.setAttribute('data-processed', 'true');
# MAGIC     var code = block.textContent.trim();
# MAGIC     var btn = document.createElement('button');
# MAGIC     btn.textContent = 'Copy';
# MAGIC     btn.style.cssText = 'position:absolute;top:8px;right:8px;padding:4px 12px;font-size:12px;background:#fff;color:#333;border:1px solid #dee2e6;border-radius:4px;cursor:pointer;font-weight:600;';
# MAGIC     btn.onmouseover = function(){ this.style.background='#e9ecef'; };
# MAGIC     btn.onmouseout = function(){ this.style.background='#fff'; };
# MAGIC     btn.onclick = function() {
# MAGIC         var t = document.createElement('textarea');
# MAGIC         t.value = code;
# MAGIC         document.body.appendChild(t);
# MAGIC         t.select();
# MAGIC         document.execCommand('copy');
# MAGIC         document.body.removeChild(t);
# MAGIC         this.textContent = 'Copied!';
# MAGIC         var b = this;
# MAGIC         setTimeout(function(){ b.textContent='Copy'; },2000);
# MAGIC     };
# MAGIC     block.style.position = 'relative';
# MAGIC     block.insertBefore(btn, block.firstChild);
# MAGIC });
# MAGIC })();
# MAGIC </script>

# COMMAND ----------

# DBTITLE 1,D1 Feature Influence Overview
# MAGIC %md
# MAGIC ### D1 Results — Which Features Most Influence pine Quality
# MAGIC
# MAGIC Approach:
# MAGIC 1. Train a Random Forest on `is_high_quality` (quality ≥ 7) with a stratified 80/20 split (seed 42)
# MAGIC 2. **Permutation importance** on the held-out test set — measures how much each feature actually drives predictions (more reliable than built-in importance)
# MAGIC 3. **Quartile analysis** — mean pine quality in the bottom vs. top quartile of each key feature, to establish direction and practical magnitude for process guidance

# COMMAND ----------

# DBTITLE 1,Feature influence: permutation importance and quartiles
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance

SEED = 42

pdf = spark.table("learn_get_started_ml_mior.default.pine_quality_table").toPandas()
features = [c for c in pdf.columns if c not in ("pine_id", "quality")]
pdf["is_high_quality"] = (pdf["quality"] >= 7).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    pdf[features], pdf["is_high_quality"], test_size=0.2, stratify=pdf["is_high_quality"], random_state=SEED
)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("rf", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED)),
])
pipeline.fit(X_train, y_train)

# --- Permutation importance on held-out test set ---
result = permutation_importance(pipeline, X_test, y_test, n_repeats=20, random_state=SEED, scoring="roc_auc")
perm_imp = pd.Series(result.importances_mean, index=features).sort_values(ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
perm_imp.sort_values().plot.barh(ax=axes[0], color="#1B5162", title="Permutation Importance (AUC drop)")
pd.Series(pipeline.named_steps["rf"].feature_importances_, index=features).sort_values().plot.barh(
    ax=axes[1], color="#9E2B25", title="Random Forest Impurity Importance"
)
fig.suptitle("Feature Influence on pine Quality")
plt.tight_layout()
plt.show()

print("Permutation importance (mean AUC drop when shuffled):")
print(perm_imp.round(4).to_string())

# --- Quartile analysis: direction & magnitude for process guidance ---
print("\nMean pine quality by feature quartile (bottom vs top 25%):")
for col in ["alcohol", "volatile_acidity", "sulphates", "citric_acid"]:
    lo = pdf.loc[pdf[col] <= pdf[col].quantile(0.25), "quality"].mean()
    hi = pdf.loc[pdf[col] >= pdf[col].quantile(0.75), "quality"].mean()
    print(f"  {col:18s} bottom-quartile: {lo:.2f} | top-quartile: {hi:.2f} | difference: {hi - lo:+.2f}")

# COMMAND ----------

# DBTITLE 1,D1 Insights — Process Guidance
# MAGIC %md
# MAGIC #### D1 Insights — Process Improvements & Ingredient Selection
# MAGIC
# MAGIC **Top influences on pine quality (permutation importance on held-out test set, AUC drop):**
# MAGIC
# MAGIC 1. **`alcohol`** (AUC drop 0.078, the clear #1) — top-quartile pines average **+0.88 quality points** over bottom-quartile pines (6.13 vs 5.25). Higher alcohol tracks riper grapes and fuller body.
# MAGIC 2. **`sulphates`** (0.058) — top-quartile pines average **+0.85 points** (6.07 vs 5.22). Sulphate additions relate to antimicrobial/antioxidant protection — apply within regulatory limits.
# MAGIC 3. **`density` & `total_sulfur_dioxide`** (0.026 / 0.025) — largely *proxy signals*: density tracks alcohol and dissolved solids, total SO₂ correlates with sulphates, so they share predictive credit with the features above.
# MAGIC 4. **`volatile_acidity`** — permutation importance is modest (0.016, partly deflated by correlation with other acids), but the quartile swing is the largest *negative* effect: top-quartile pines score **−0.81 points** (5.30 vs 6.12). This is the vinegar-fault acid — keep it low via fermentation hygiene and oxygen control.
# MAGIC 5. **`citric_acid`** (+0.43-point quartile swing) — modest positive influence, adds freshness/acidity balance.
# MAGIC
# MAGIC **Process recommendations**
# MAGIC - Prioritize grape ripeness at harvest (alcohol proxy) and strict fermentation hygiene to suppress volatile acidity — the two biggest levers.
# MAGIC - Review SO₂/sulphate management as the secondary lever.
# MAGIC - `residual_sugar`, `free_sulfur_dioxide`, `pH`, and `chlorides` add little standalone signal — candidates to drop from a leaner monitoring dashboard (though `density`/`pH` remain useful QC safety indicators).
# MAGIC
# MAGIC **Ingredient selection** — favor lots with high ripeness and low volatile acidity; small additions of citric acid and sulphates may help, within legal limits.

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ### D2. Train and Compare Models
# MAGIC
# MAGIC Use the same process as above to execute the next prompt:
# MAGIC
# MAGIC 1. Select this cell to ensure any code cells Genie Code generates will be placed immediately below this cell.
# MAGIC 2. Click the **Copy** button below and paste the prompt into Genie Code's input box.
# MAGIC
# MAGIC <div class="code-block-light" data-language="text">
# MAGIC Train multiple machine learning models on our prepared dataset to predict pine quality using the most important features. Compare different algorithms (e.g., Random Forest, Gradient Boosting, Linear models) and evaluate them using appropriate metrics. Show me model performance comparisons and feature importance.
# MAGIC
# MAGIC Place any generated cells immediately below the currently selected cell.
# MAGIC </div>
# MAGIC
# MAGIC <style id="code-block-light-css">
# MAGIC .code-block-light {
# MAGIC     position: relative;
# MAGIC     margin: 16px 0;
# MAGIC     background: #f8f9fa;
# MAGIC     border: 1px solid #dee2e6;
# MAGIC     border-radius: 8px;
# MAGIC     padding: 16px 20px;
# MAGIC     padding-right: 80px;
# MAGIC     font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
# MAGIC     font-size: 0.95em;
# MAGIC     line-height: 1.5;
# MAGIC     color: #333;
# MAGIC     white-space: pre-wrap;
# MAGIC }
# MAGIC </style>
# MAGIC
# MAGIC <script>
# MAGIC (function(){
# MAGIC document.querySelectorAll('.code-block-light').forEach(function(block) {
# MAGIC     if (block.getAttribute('data-processed')) return;
# MAGIC     block.setAttribute('data-processed', 'true');
# MAGIC     var code = block.textContent.trim();
# MAGIC     var btn = document.createElement('button');
# MAGIC     btn.textContent = 'Copy';
# MAGIC     btn.style.cssText = 'position:absolute;top:8px;right:8px;padding:4px 12px;font-size:12px;background:#fff;color:#333;border:1px solid #dee2e6;border-radius:4px;cursor:pointer;font-weight:600;';
# MAGIC     btn.onmouseover = function(){ this.style.background='#e9ecef'; };
# MAGIC     btn.onmouseout = function(){ this.style.background='#fff'; };
# MAGIC     btn.onclick = function() {
# MAGIC         var t = document.createElement('textarea');
# MAGIC         t.value = code;
# MAGIC         document.body.appendChild(t);
# MAGIC         t.select();
# MAGIC         document.execCommand('copy');
# MAGIC         document.body.removeChild(t);
# MAGIC         this.textContent = 'Copied!';
# MAGIC         var b = this;
# MAGIC         setTimeout(function(){ b.textContent='Copy'; },2000);
# MAGIC     };
# MAGIC     block.style.position = 'relative';
# MAGIC     block.insertBefore(btn, block.firstChild);
# MAGIC });
# MAGIC })();
# MAGIC </script>

# COMMAND ----------

# DBTITLE 1,D2 Model Comparison Overview
# MAGIC %md
# MAGIC ### D2 Results — Train and Compare Models (`is_high_quality`)
# MAGIC
# MAGIC - **Features**: the six most influential from the D1 permutation analysis — `alcohol`, `sulphates`, `density`, `total_sulfur_dioxide`, `volatile_acidity`, `citric_acid`
# MAGIC - **Algorithms**: Logistic Regression (linear baseline), Random Forest, Gradient Boosting — each a full sklearn `Pipeline` (scaling where needed)
# MAGIC - **Evaluation**: stratified 80/20 split (seed 42); F1-score, ROC-AUC, and average precision (PR-AUC) on the held-out test set
# MAGIC - **Tracking**: every model logged as an MLflow run with metrics, params, and the fitted pipeline (signature + input example)
# MAGIC - **Comparison**: side-by-side metric chart + feature-importance charts for the tree models

# COMMAND ----------

# DBTITLE 1,Train and compare three algorithms with MLflow
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score, accuracy_score

SEED = 42
TOP_FEATURES = ["alcohol", "sulphates", "density", "total_sulfur_dioxide", "volatile_acidity", "citric_acid"]

pdf = spark.table("learn_get_started_ml_mior.default.pine_quality_table").toPandas()
pdf["is_high_quality"] = (pdf["quality"] >= 7).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    pdf[TOP_FEATURES], pdf["is_high_quality"], test_size=0.2,
    stratify=pdf["is_high_quality"], random_state=SEED
)

MODELS = {
    "logistic_regression": Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
    ]),
    "random_forest": Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED)),
    ]),
    "gradient_boosting": Pipeline([
        ("scaler", StandardScaler()),
        ("gb", GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, random_state=SEED)),
    ]),
}

results = []
for name, pipe in MODELS.items():
    with mlflow.start_run(run_name=name) as run:
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        metrics = {
            "f1_score": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_prob),
            "pr_auc": average_precision_score(y_test, y_prob),
            "accuracy": accuracy_score(y_test, y_pred),
        }
        mlflow.log_params({"model": name, "features": TOP_FEATURES, "test_size": 0.2, "seed": SEED})
        mlflow.log_metrics(metrics)

        # Refit on all rows, then log the deployable pipeline
        pipe.fit(pdf[TOP_FEATURES], pdf["is_high_quality"])
        sig_input = X_test.head(100)
        mlflow.sklearn.log_model(
            pipe, name="model",
            signature=infer_signature(sig_input, pipe.predict(sig_input)),
            input_example=X_test.head(3),
        )

        results.append({"model": name, "run_id": run.info.run_id, **metrics})

comparison = pd.DataFrame(results).set_index("model").sort_values("roc_auc", ascending=False)
print("Model comparison on held-out test set:")
print(comparison.round(3).to_string())

# COMMAND ----------

# DBTITLE 1,Model comparison chart and feature importance
import matplotlib.pyplot as plt

# --- Side-by-side metric comparison ---
fig, ax = plt.subplots(figsize=(9, 4))
comparison[["roc_auc", "pr_auc", "f1_score", "accuracy"]].plot.bar(ax=ax, rot=0)
ax.set_title("Model Performance Comparison — is_high_quality")
ax.set_ylim(0, 1)
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()

# --- Feature importance from the tree models ---
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, (name, step_name) in zip(axes, [("random_forest", "rf"), ("gradient_boosting", "gb")]):
    imp = MODELS[name].named_steps[step_name].feature_importances_
    pd.Series(imp, index=TOP_FEATURES).sort_values().plot.barh(
        ax=ax, color="#1B5162", title=f"{name} — feature importance"
    )
fig.suptitle("Feature Importance — Tree Ensembles")
plt.tight_layout()
plt.show()

# COMMAND ----------

# DBTITLE 1,D2 Insights — Model Comparison
# MAGIC %md
# MAGIC #### D2 Insights — Model Comparison
# MAGIC
# MAGIC **Results on the held-out test set (this run):**
# MAGIC
# MAGIC | Model | ROC-AUC | PR-AUC | F1 | Accuracy |
# MAGIC | --- | --- | --- | --- | --- |
# MAGIC | Random Forest | **0.882** | **0.578** | 0.500 | **0.886** |
# MAGIC | Logistic Regression | 0.861 | 0.522 | **0.510** | 0.790 |
# MAGIC | Gradient Boosting | 0.877 | 0.517 | 0.407 | 0.860 |
# MAGIC
# MAGIC - **Random Forest is the champion**: best ROC-AUC (0.882), PR-AUC (0.578), and accuracy (0.886). **Logistic Regression** is a remarkably strong baseline — best F1 (0.510) at the cost of more false positives (accuracy 0.79), which may be acceptable if flagging every candidate high-quality pine matters more than precision.
# MAGIC - **F1-scores are systematically lower than AUCs** because the positive class is only ~13.5% of the data — ranking ability is good, but the 0.5 threshold under/over-predicts the rare class. Threshold tuning on a validation split is the standard remedy (and the next lever if F1 matters most).
# MAGIC - **Feature importance agrees with the D1 permutation analysis**: `alcohol`, `sulphates`, and `volatile_acidity` dominate; `density` shares credit with alcohol (proxy), `citric_acid` is minor.
# MAGIC - All three runs (with deployable pipelines, signatures, and input examples) are in the notebook experiment — compare them in the **Experiments** pane. Random Forest (run `4e3c43b6dba4454b8bc84b8d4809e1ae`) is the candidate to tune in D3 and register to Unity Catalog in section E.

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ### D3. Model Optimization and Hyperparameter Tuning
# MAGIC
# MAGIC Please note: The code that Genie Code produces may take more than 10 minutes to execute. If you do not have time to accomplish this, please skip this part of the demo.
# MAGIC
# MAGIC Use Genie Code to optimize your best-performing model through hyperparameter tuning.
# MAGIC
# MAGIC Use the same process as above to execute the next prompt:
# MAGIC
# MAGIC 1. Select this cell to ensure any code cells Genie Code generates will be placed immediately below this cell.
# MAGIC 2. Click the **Copy** button below and paste the prompt into Genie Code's input box.
# MAGIC
# MAGIC <div class="code-block-light" data-language="text">
# MAGIC Perform hyperparameter tuning on the best-performing model from our comparison. Use techniques like grid search or random search to optimize model performance. Show me the improvement in metrics after tuning.
# MAGIC
# MAGIC Place any generated cells immediately below the currently selected cell.
# MAGIC </div>
# MAGIC
# MAGIC <style id="code-block-light-css">
# MAGIC .code-block-light {
# MAGIC     position: relative;
# MAGIC     margin: 16px 0;
# MAGIC     background: #f8f9fa;
# MAGIC     border: 1px solid #dee2e6;
# MAGIC     border-radius: 8px;
# MAGIC     padding: 16px 20px;
# MAGIC     padding-right: 80px;
# MAGIC     font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
# MAGIC     font-size: 0.95em;
# MAGIC     line-height: 1.5;
# MAGIC     color: #333;
# MAGIC     white-space: pre-wrap;
# MAGIC }
# MAGIC </style>
# MAGIC
# MAGIC <script>
# MAGIC (function(){
# MAGIC document.querySelectorAll('.code-block-light').forEach(function(block) {
# MAGIC     if (block.getAttribute('data-processed')) return;
# MAGIC     block.setAttribute('data-processed', 'true');
# MAGIC     var code = block.textContent.trim();
# MAGIC     var btn = document.createElement('button');
# MAGIC     btn.textContent = 'Copy';
# MAGIC     btn.style.cssText = 'position:absolute;top:8px;right:8px;padding:4px 12px;font-size:12px;background:#fff;color:#333;border:1px solid #dee2e6;border-radius:4px;cursor:pointer;font-weight:600;';
# MAGIC     btn.onmouseover = function(){ this.style.background='#e9ecef'; };
# MAGIC     btn.onmouseout = function(){ this.style.background='#fff'; };
# MAGIC     btn.onclick = function() {
# MAGIC         var t = document.createElement('textarea');
# MAGIC         t.value = code;
# MAGIC         document.body.appendChild(t);
# MAGIC         t.select();
# MAGIC         document.execCommand('copy');
# MAGIC         document.body.removeChild(t);
# MAGIC         this.textContent = 'Copied!';
# MAGIC         var b = this;
# MAGIC         setTimeout(function(){ b.textContent='Copy'; },2000);
# MAGIC     };
# MAGIC     block.style.position = 'relative';
# MAGIC     block.insertBefore(btn, block.firstChild);
# MAGIC });
# MAGIC })();
# MAGIC </script>

# COMMAND ----------

# DBTITLE 1,D3 Tuning Overview
# MAGIC %md
# MAGIC ### D3 Results — Hyperparameter Tuning (Random Forest)
# MAGIC
# MAGIC - **Model**: Random Forest — the D2 champion (ROC-AUC 0.882)
# MAGIC - **Method**: `RandomizedSearchCV` — 50 random combinations, 5-fold stratified CV, **on the training split only** (the test set stays untouched until final evaluation)
# MAGIC - **Optimization metric**: ROC-AUC (the metric the champion was selected on); F1, PR-AUC, and accuracy reported for the full picture
# MAGIC - **Baseline**: default-parameter Random Forest refit on the same split (seed 42) for an exact before/after comparison
# MAGIC - **Tracking**: best parameters, CV results, and the tuned pipeline logged to MLflow

# COMMAND ----------

# DBTITLE 1,Randomized search tuning and improvement
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score, accuracy_score
from scipy.stats import randint

SEED = 42
TOP_FEATURES = ["alcohol", "sulphates", "density", "total_sulfur_dioxide", "volatile_acidity", "citric_acid"]

pdf = spark.table("learn_get_started_ml_mior.default.pine_quality_table").toPandas()
pdf["is_high_quality"] = (pdf["quality"] >= 7).astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    pdf[TOP_FEATURES], pdf["is_high_quality"], test_size=0.2,
    stratify=pdf["is_high_quality"], random_state=SEED
)

def make_rf(**params):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(class_weight="balanced", random_state=SEED, **params)),
    ])

def evaluate(pipe):
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    return {
        "roc_auc": roc_auc_score(y_test, y_prob),
        "pr_auc": average_precision_score(y_test, y_prob),
        "f1_score": f1_score(y_test, y_pred),
        "accuracy": accuracy_score(y_test, y_pred),
    }

# --- Baseline: default Random Forest on the same split ---
baseline = make_rf(n_estimators=300)
baseline.fit(X_train, y_train)
baseline_metrics = evaluate(baseline)

# --- Randomized search over RF hyperparameters (training split only) ---
param_distributions = {
    "rf__n_estimators": randint(100, 600),
    "rf__max_depth": [None, 4, 6, 8, 12, 20],
    "rf__min_samples_leaf": [1, 2, 4, 8],
    "rf__max_features": ["sqrt", "log2", 0.5, 1.0],
    "rf__min_samples_split": [2, 5, 10],
}
search = RandomizedSearchCV(
    make_rf(), param_distributions, n_iter=50, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
    scoring="roc_auc", random_state=SEED, n_jobs=-1,
)
search.fit(X_train, y_train)
print(f"Best CV ROC-AUC: {search.best_score_:.3f}")
print(f"Best parameters: {search.best_params_}")

# --- Final evaluation on the untouched test set ---
tuned_metrics = evaluate(search.best_estimator_)

improvement = pd.DataFrame({
    "baseline": baseline_metrics,
    "tuned": tuned_metrics,
    "change": {k: tuned_metrics[k] - baseline_metrics[k] for k in baseline_metrics},
}).round(3)
improvement["change"] = improvement["change"].map(lambda v: f"{v:+.3f}")
print("\nImprovement on held-out test set (default -> tuned Random Forest):")
print(improvement.to_string())

# --- Log tuned model to MLflow ---
with mlflow.start_run(run_name="random_forest_tuned") as run:
    mlflow.log_params({k.replace("rf__", ""): str(v) for k, v in search.best_params_.items()})
    mlflow.log_metrics({f"test_{k}": v for k, v in tuned_metrics.items()} | {"cv_roc_auc": search.best_score_})
    # Refit best estimator on all rows, then log the deployable pipeline
    best_pipe = make_rf(**{k.replace("rf__", ""): v for k, v in search.best_params_.items()})
    best_pipe.fit(pdf[TOP_FEATURES], pdf["is_high_quality"])
    sig_input = X_test.head(100)
    mlflow.sklearn.log_model(
        best_pipe, name="model",
        signature=infer_signature(sig_input, best_pipe.predict(sig_input)),
        input_example=X_test.head(3),
    )
    print(f"\nMLflow run ID: {run.info.run_id}")

# COMMAND ----------

# DBTITLE 1,D3 Insights — Tuning
# MAGIC %md
# MAGIC #### D3 Insights — Tuning Improvement
# MAGIC
# MAGIC **Outcome of this run:** the best CV configuration (`max_features='log2'`, `min_samples_split=5`, `n_estimators=151`, unlimited depth) reached **CV ROC-AUC 0.898**, but on the held-out test set it **did not beat the default Random Forest**:
# MAGIC
# MAGIC | Metric | Baseline (default) | Tuned | Change |
# MAGIC | --- | --- | --- | --- |
# MAGIC | ROC-AUC | 0.882 | 0.878 | −0.004 |
# MAGIC | PR-AUC | 0.578 | 0.561 | −0.017 |
# MAGIC | F1 | 0.500 | 0.491 | −0.009 |
# MAGIC | Accuracy | 0.886 | 0.873 | −0.013 |
# MAGIC
# MAGIC **Interpretation**
# MAGIC - The default Random Forest was already at (or past) the optimum for ~1,100 rows — the small CV gain (0.898 vs ~0.89 default) was fold noise that didn't transfer to the test set.
# MAGIC - This is a normal and useful result: it tells us **hyperparameters are not the bottleneck**. The realistic levers for better F1 are threshold tuning (the 13.5% positive class makes the 0.5 threshold suboptimal) and more/better data — not more search.
# MAGIC - **The D2 default Random Forest run (`4e3c43b6dba4454b8bc84b8d4809e1ae`) remains the champion** to register in section E. The tuned run (`aca3188b5edb41ffa0aef416c229790a`) is logged alongside it in MLflow for comparison in the **Experiments** pane.

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ## E. Make an MLflow Run and Register the Model in Unity Catalog
# MAGIC
# MAGIC In this section, we will register our best model to **Unity Catalog**.
# MAGIC
# MAGIC ### E1. Why Register Models?
# MAGIC
# MAGIC Registering models in Unity Catalog provides:
# MAGIC
# MAGIC - Centralized governance and discoverability
# MAGIC - Access control and auditing
# MAGIC - A versioned, reusable model artifact (`ModelName` + `Version`)
# MAGIC - A clear path to deployment using **Model Serving**
# MAGIC
# MAGIC Use the same process as above to execute the next prompt:
# MAGIC
# MAGIC 1. Select this cell to ensure any code cells Genie Code generates will be placed immediately below this cell.
# MAGIC 2. Click the **Copy** button below and paste the prompt into Genie Code's input box.
# MAGIC
# MAGIC <div class="code-block-light" data-language="text">
# MAGIC Please run the best model using MLflow and register the model in Unity Catalog using the current default catalog and schema. Name the model "genie_model". Then, set the alias of this model to "genie-generated".
# MAGIC
# MAGIC Place any generated cells immediately below the currently selected cell.
# MAGIC </div>
# MAGIC
# MAGIC <style id="code-block-light-css">
# MAGIC .code-block-light {
# MAGIC     position: relative;
# MAGIC     margin: 16px 0;
# MAGIC     background: #f8f9fa;
# MAGIC     border: 1px solid #dee2e6;
# MAGIC     border-radius: 8px;
# MAGIC     padding: 16px 20px;
# MAGIC     padding-right: 80px;
# MAGIC     font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
# MAGIC     font-size: 0.95em;
# MAGIC     line-height: 1.5;
# MAGIC     color: #333;
# MAGIC     white-space: pre-wrap;
# MAGIC }
# MAGIC </style>
# MAGIC
# MAGIC <script>
# MAGIC (function(){
# MAGIC document.querySelectorAll('.code-block-light').forEach(function(block) {
# MAGIC     if (block.getAttribute('data-processed')) return;
# MAGIC     block.setAttribute('data-processed', 'true');
# MAGIC     var code = block.textContent.trim();
# MAGIC     var btn = document.createElement('button');
# MAGIC     btn.textContent = 'Copy';
# MAGIC     btn.style.cssText = 'position:absolute;top:8px;right:8px;padding:4px 12px;font-size:12px;background:#fff;color:#333;border:1px solid #dee2e6;border-radius:4px;cursor:pointer;font-weight:600;';
# MAGIC     btn.onmouseover = function(){ this.style.background='#e9ecef'; };
# MAGIC     btn.onmouseout = function(){ this.style.background='#fff'; };
# MAGIC     btn.onclick = function() {
# MAGIC         var t = document.createElement('textarea');
# MAGIC         t.value = code;
# MAGIC         document.body.appendChild(t);
# MAGIC         t.select();
# MAGIC         document.execCommand('copy');
# MAGIC         document.body.removeChild(t);
# MAGIC         this.textContent = 'Copied!';
# MAGIC         var b = this;
# MAGIC         setTimeout(function(){ b.textContent='Copy'; },2000);
# MAGIC     };
# MAGIC     block.style.position = 'relative';
# MAGIC     block.insertBefore(btn, block.firstChild);
# MAGIC });
# MAGIC })();
# MAGIC </script>

# COMMAND ----------

# DBTITLE 1,E1 Registration Overview
# MAGIC %md
# MAGIC ### E1 Results — Register the Champion Model in Unity Catalog
# MAGIC
# MAGIC - **Model**: the D2 champion Random Forest pipeline (ROC-AUC 0.882), MLflow run `4e3c43b6dba4454b8bc84b8d4809e1ae` — reusing its logged artifact (signature + input example already verified)
# MAGIC - **Validation**: isolated serving-readiness check (`env_manager="uv"`) that installs the model's dependencies from scratch and predicts on the stored input example — proving the artifact works in a fresh serving container
# MAGIC - **Registration**: `learn_get_started_ml_mior.default.genie_model` (current default catalog and schema) with the alias **`genie-generated`**

# COMMAND ----------

# DBTITLE 1,E1 Validate artifact for serving
import mlflow

MODEL_URI = "runs:/4e3c43b6dba4454b8bc84b8d4809e1ae/model"  # D2 champion: default Random Forest

# --- Validate the unregistered artifact for serving ---
pyfunc_model = mlflow.pyfunc.load_model(MODEL_URI)
assert pyfunc_model.metadata.signature is not None, "logged model has no signature"
assert pyfunc_model.input_example is not None, "logged model has no input example"

# Isolated check: fresh environment (uv), installs declared requirements from scratch
result = mlflow.models.predict(
    model_uri=MODEL_URI,
    input_data=pyfunc_model.input_example,
    env_manager="uv",
)
print("Isolated serving check passed. Prediction on stored input example:")
print(result)

# COMMAND ----------

# DBTITLE 1,E1 Register in Unity Catalog and set alias
from mlflow import MlflowClient

REGISTERED_MODEL_NAME = "learn_get_started_ml_mior.default.genie_model"  # current default catalog & schema
MODEL_ALIAS = "genie-generated"

# --- Register the validated artifact in Unity Catalog ---
mlflow.set_registry_uri("databricks-uc")
registered_version = mlflow.register_model(
    model_uri=MODEL_URI,
    name=REGISTERED_MODEL_NAME,
    await_registration_for=300,
)
model_version = registered_version.version
print(f"Registered: {REGISTERED_MODEL_NAME} version {model_version}")

# --- Set the requested alias ---
registry_client = MlflowClient(registry_uri="databricks-uc")
registry_client.set_registered_model_alias(
    name=REGISTERED_MODEL_NAME,
    alias=MODEL_ALIAS,
    version=model_version,
)

# --- Verify ---
by_alias = registry_client.get_model_version_by_alias(REGISTERED_MODEL_NAME, MODEL_ALIAS)
print(f"Alias '{MODEL_ALIAS}' -> version {by_alias.version} (registered {by_alias.creation_timestamp})")
loaded = mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL_NAME}@{MODEL_ALIAS}")
print("Smoke test — load by alias and predict on input example:")
print(loaded.predict(pyfunc_model.input_example))
print(f"\nModel URI: models:/{REGISTERED_MODEL_NAME}/{model_version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### E2. Verify in the Databricks UI
# MAGIC
# MAGIC To confirm that your model was successfully registered in Unity Catalog:
# MAGIC
# MAGIC 1. In the left sidebar, click **Catalog**.
# MAGIC 2. Open the catalog and schema created during classroom setup.
# MAGIC 3. Select the **Models** tab.
# MAGIC
# MAGIC The model is now ready for deployment using **Databricks Model Serving**, which we will talk about shortly.

# COMMAND ----------

# MAGIC %md
# MAGIC ## F. Model Interpretation and Business Insights
# MAGIC
# MAGIC The final step involves interpreting your machine learning results and extracting actionable business insights.

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ### F1. Business Recommendations and Next Steps
# MAGIC
# MAGIC Use the same process as above to execute the next prompt:
# MAGIC
# MAGIC 1. Select this cell to ensure any code cells Genie Code generates will be placed immediately below this cell.
# MAGIC 2. Click the **Copy** button below and paste the prompt into Genie Code's input box.
# MAGIC
# MAGIC <div class="code-block-light" data-language="text">
# MAGIC Based on our EDA and machine learning results, provide business recommendations and actionable insights. What should stakeholders know about the patterns we discovered? What are the next steps for deploying or improving this model?
# MAGIC
# MAGIC Place any generated cells immediately below the currently selected cell.
# MAGIC </div>
# MAGIC
# MAGIC <style id="code-block-light-css">
# MAGIC .code-block-light {
# MAGIC     position: relative;
# MAGIC     margin: 16px 0;
# MAGIC     background: #f8f9fa;
# MAGIC     border: 1px solid #dee2e6;
# MAGIC     border-radius: 8px;
# MAGIC     padding: 16px 20px;
# MAGIC     padding-right: 80px;
# MAGIC     font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
# MAGIC     font-size: 0.95em;
# MAGIC     line-height: 1.5;
# MAGIC     color: #333;
# MAGIC     white-space: pre-wrap;
# MAGIC }
# MAGIC </style>
# MAGIC
# MAGIC <script>
# MAGIC (function(){
# MAGIC document.querySelectorAll('.code-block-light').forEach(function(block) {
# MAGIC     if (block.getAttribute('data-processed')) return;
# MAGIC     block.setAttribute('data-processed', 'true');
# MAGIC     var code = block.textContent.trim();
# MAGIC     var btn = document.createElement('button');
# MAGIC     btn.textContent = 'Copy';
# MAGIC     btn.style.cssText = 'position:absolute;top:8px;right:8px;padding:4px 12px;font-size:12px;background:#fff;color:#333;border:1px solid #dee2e6;border-radius:4px;cursor:pointer;font-weight:600;';
# MAGIC     btn.onmouseover = function(){ this.style.background='#e9ecef'; };
# MAGIC     btn.onmouseout = function(){ this.style.background='#fff'; };
# MAGIC     btn.onclick = function() {
# MAGIC         var t = document.createElement('textarea');
# MAGIC         t.value = code;
# MAGIC         document.body.appendChild(t);
# MAGIC         t.select();
# MAGIC         document.execCommand('copy');
# MAGIC         document.body.removeChild(t);
# MAGIC         this.textContent = 'Copied!';
# MAGIC         var b = this;
# MAGIC         setTimeout(function(){ b.textContent='Copy'; },2000);
# MAGIC     };
# MAGIC     block.style.position = 'relative';
# MAGIC     block.insertBefore(btn, block.firstChild);
# MAGIC });
# MAGIC })();
# MAGIC </script>

# COMMAND ----------

# DBTITLE 1,F1 Stakeholder Summary Chart
import pandas as pd
import matplotlib.pyplot as plt

# --- Stakeholder summary: quality-point swing between bottom and top quartiles ---
pdf = spark.table("learn_get_started_ml_mior.default.pine_quality_table").toPandas()

levers = {
    "alcohol (ripeness)": 0, "sulphates (SO₂ mgmt)": 0,
    "citric_acid (freshness)": 0, "volatile_acidity (fault)": 0,
}
for col, key in [("alcohol", "alcohol (ripeness)"), ("sulphates", "sulphates (SO₂ mgmt)"),
                 ("citric_acid", "citric_acid (freshness)"), ("volatile_acidity", "volatile_acidity (fault)")]:
    lo = pdf.loc[pdf[col] <= pdf[col].quantile(0.25), "quality"].mean()
    hi = pdf.loc[pdf[col] >= pdf[col].quantile(0.75), "quality"].mean()
    levers[key] = hi - lo

fig, ax = plt.subplots(figsize=(9, 4))
pd.Series(levers).sort_values().plot.barh(ax=ax, color=["#9E2B25" if v < 0 else "#1B5162" for v in sorted(levers.values())])
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("quality points: top quartile minus bottom quartile")
ax.set_title("Process Levers — pine Quality Impact (quartile comparison)")
plt.tight_layout()
plt.show()

# --- Model performance snapshot (from D2/D3 held-out test results) ---
print("Champion model (Random Forest, genie_model v1): ROC-AUC 0.882 | PR-AUC 0.578 | F1 0.500 | Accuracy 0.886")

# COMMAND ----------

# DBTITLE 1,F1 Business Recommendations
# MAGIC %md
# MAGIC ## F1 Results — Business Recommendations & Next Steps
# MAGIC
# MAGIC ### What stakeholders should know
# MAGIC
# MAGIC **The chemistry that drives quality**
# MAGIC - **Ripeness wins**: pines in the top `alcohol` quartile score **+0.88 quality points** on average over the bottom quartile — the single strongest signal in the data.
# MAGIC - **Fault avoidance matters as much as ripeness**: top-quartile `volatile_acidity` (the vinegar-fault acid) pines score **−0.81 points**. Fermentation hygiene and oxygen control are as valuable as better grapes.
# MAGIC - **SO₂/sulphate management** is the second positive lever (**+0.85 points** top vs. bottom quartile), within regulatory limits; `citric_acid` adds freshness (**+0.43**).
# MAGIC - **Everything else is noise at this scale**: residual sugar, free SO₂, pH, and chlorides showed no meaningful standalone relationship with quality — they don't belong on a lean process dashboard (density/pH remain useful QC safety checks).
# MAGIC - **Caveat**: quality scores come from a human tasting panel, so the model captures only the chemistry-driven share of quality; pinemaking choices outside these measurements (oak, terroir, blend) are not represented.
# MAGIC
# MAGIC **What the model can and cannot do**
# MAGIC - The registered champion (`learn_get_started_ml_mior.default.genie_model` v1, alias `genie-generated`) **ranks pines well — ROC-AUC 0.882** — but only ~13.5% of pines are high quality, so at the default threshold F1 is 0.50 and it misses roughly half of the rare gems.
# MAGIC - **Use it as a triage/ranking tool** (prioritize which lots get premium blending, extended aging, or expert tasting) rather than a hard accept/reject classifier.
# MAGIC - Hyperparameter tuning did not improve the default model — performance is limited by data, not parameters.
# MAGIC
# MAGIC ### Recommended actions
# MAGIC
# MAGIC | Priority | Action | Expected impact |
# MAGIC | --- | --- | --- |
# MAGIC | 1 | Harvest at higher ripeness (target top-quartile alcohol for premium lines) | ~+0.9 quality points (quartile comparison) |
# MAGIC | 2 | Strengthen fermentation hygiene & oxygen control to suppress volatile acidity | Avoids ~0.8-point quality loss |
# MAGIC | 3 | Review SO₂/sulphate additions toward top-quartile practice | ~+0.9 points (quartile comparison) |
# MAGIC | 4 | Use the model to rank new lots for expert tasting / premium allocation | Cuts expert-tasting workload while catching most high-potential lots |
# MAGIC
# MAGIC ### Next steps for the model
# MAGIC
# MAGIC **Deploy**
# MAGIC - The model is registered in Unity Catalog and ready for **Model Serving** — deploying an endpoint takes ~15 minutes and gives a REST API for lab-result triage at intake.
# MAGIC - Enable an inference table at deployment to capture predictions for drift monitoring and future labels.
# MAGIC
# MAGIC **Improve**
# MAGIC - **Tune the decision threshold** to the business cost of a missed gem vs. a wasted expert tasting — the highest-leverage change (F1 is threshold-limited, not model-limited).
# MAGIC - **Get more data**: only 1,144 pines with 154 high-quality examples; each vintage adds training signal. White-pine data may also generalize differently.
# MAGIC - **Engineered features** to try: `bound_sulfur_dioxide` (total − free), `total_acidity`, and interaction terms.
# MAGIC - **Retrain per vintage** and monitor feature drift (especially alcohol and volatile acidity distributions) via the inference table.
# MAGIC
# MAGIC **Govern**
# MAGIC - Keep the `genie-generated` alias pointing at the validated champion; move aliases only after a challenger beats it on the same held-out protocol.
# MAGIC - All runs remain comparable in the notebook's MLflow experiment for auditability.

# COMMAND ----------

# MAGIC %md
# MAGIC ## G. Conclusion
# MAGIC
# MAGIC In this demo, you learned how to use **Databricks Genie Code (Agent Mode)** to accelerate common data science workflows in Databricks. By completing this demo, you were able to use Agent Mode prompts to generate ML workflows and register champion models to Unity Catalog.
# MAGIC
# MAGIC Key takeaways:
# MAGIC - **Agent Mode** provides an AutoML-like experience with more control and transparency
# MAGIC - You can use natural language prompts to generate end-to-end ML workflows
# MAGIC - Agent Mode integrates seamlessly with **MLflow** for experiment tracking
# MAGIC - Trained models can be registered in **Unity Catalog** for governance and deployment
# MAGIC
# MAGIC In the next lesson, you will explore **Databricks Model Serving** and learn how to deploy registered models for real-time inference using serving endpoints. This will allow you to serve models trained in this course, whether built manually or generated using Genie Code.

# COMMAND ----------

# MAGIC %md
# MAGIC &copy; 2026 Databricks, Inc. All rights reserved. Apache, Apache Spark, Spark, the Spark Logo, Apache Iceberg, Iceberg, and the Apache Iceberg logo are trademarks of the <a href="https://www.apache.org/" target="_blank">Apache Software Foundation</a>.<br/><br/><a href="https://databricks.com/privacy-policy" target="_blank">Privacy Policy</a> | <a href="https://databricks.com/terms-of-use" target="_blank">Terms of Use</a> | <a href="https://help.databricks.com/" target="_blank">Support</a>