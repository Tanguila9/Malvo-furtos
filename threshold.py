#import pandas as pd
#import matplotlib.pyplot as plt
#
#df = pd.read_csv("confidences.csv")
#
## Filtra apenas predições da classe FURTO (prob_furto > 0.5)
#df_furto_pred = df[df['pred_class'] == 'FURTO']
#
#plt.figure(figsize=(10,5))
#plt.hist(df_furto_pred[df_furto_pred['true_label']==0]['confidence'], 
#         bins=20, alpha=0.7, label='Normais (falsos positivos)', color='blue')
#plt.hist(df_furto_pred[df_furto_pred['true_label']==1]['confidence'], 
#         bins=20, alpha=0.7, label='Furtos (verdadeiros positivos)', color='red')
#plt.xlabel('Confiança da predição FURTO')
#plt.ylabel('Frequência')
#plt.legend()
#plt.title('Distribuição de confianças para predições FURTO')
#plt.show()


import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_curve, f1_score, confusion_matrix

df = pd.read_csv("confidences.csv")

# Para análise de threshold, precisamos das probabilidades da classe FURTO
y_true = df['true_label'].values
y_prob = df['prob_furto'].values  # usa a probabilidade, não a classe predita

# Calcula precisão, recall e thresholds
precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)

# Adiciona um threshold extra no final para completar o tamanho
thresholds = np.append(thresholds, 1.0)

# Calcula F1-score para cada threshold
f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-9)

# Encontra threshold que maximiza F1
best_f1_idx = np.argmax(f1_scores)
best_f1_thresh = thresholds[best_f1_idx]
best_f1_score = f1_scores[best_f1_idx]

# Índice de Youden (TPR - FPR) usando a curva ROC
from sklearn.metrics import roc_curve
fpr, tpr, roc_thresh = roc_curve(y_true, y_prob)
youden_idx = np.argmax(tpr - fpr)
best_youden_thresh = roc_thresh[youden_idx]

# Threshold que limita falsos positivos a 10% (ajustável)
target_fpr = 0.10
fpr, tpr, thresh_fpr = roc_curve(y_true, y_prob)
idx_fpr = np.argmin(np.abs(fpr - target_fpr))
thresh_fpr_10 = thresh_fpr[idx_fpr]

# Threshold que limita falsos positivos a 5%
target_fpr2 = 0.05
idx_fpr2 = np.argmin(np.abs(fpr - target_fpr2))
thresh_fpr_5 = thresh_fpr[idx_fpr2]

print("SUGESTÃO DE THRESHOLDS PARA prob_furto")
print(f"Threshold que maximiza F1-score:        {best_f1_thresh:.4f} (F1={best_f1_score:.4f})")
print(f"Threshold pelo índice de Youden:        {best_youden_thresh:.4f}")
print(f"Threshold para FPR ~10%:                {thresh_fpr_10:.4f}")
print(f"Threshold para FPR ~5% (mais seguro):   {thresh_fpr_5:.4f}")

# Tabela com métricas para alguns thresholds candidatos
candidates = [0.5, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
print("\nMétricas para thresholds candidatos:")
print("Thresh | Precisão | Recall  | F1      | Falsos Pos (est.)")
print("-"*60)

for th in candidates:
    y_pred_th = (y_prob >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_th).ravel()
    precision = tp / (tp + fp) if (tp+fp) > 0 else 0
    recall = tp / (tp + fn) if (tp+fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision+recall) > 0 else 0
    fp_rate = fp / (fp + tn) if (fp+tn) > 0 else 0
    print(f"{th:.2f}   | {precision:.4f}  | {recall:.4f}  | {f1:.4f}  | {fp_rate:.4f}")

# Média das confianças por classe verdadeira
print("\n" + "="*60)
print("ESTATÍSTICAS DAS CONFIANÇAS (prob_furto)")
for label, name in [(0, 'Normal'), (1, 'Furto')]:
    subset = df[df['true_label'] == label]['prob_furto']
    print(f"{name}: média={subset.mean():.4f}, mediana={subset.median():.4f}, desvio={subset.std():.4f}")