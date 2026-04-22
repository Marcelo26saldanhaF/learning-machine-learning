#%%
import pandas as pd
# %%
#case:
# A partir de informacoes documentadas
#por seus generais, o conselho
#exige da equipe de War Analytis insights
#capazes de estancar o sangramento e manter
# a galaxia sob o comando do senado galatico

df=pd.read_parquet("data/dados_clones.parquet")

df.head()

# %%
df.columns=['p2o_master_id', 'Massa(em kilos)', 'General Jedi encarregado',
       'Estatura(cm)', 'Distância Ombro a ombro', 'Tamanho do crânio',
       'Tamanho dos pés', 'Tempo de existência(em meses)', 'Status']
# %%
proportion=df.groupby(by=["General Jedi encarregado"])["Status"].value_counts(normalize=True)

# %%
total=df.groupby(by=["General Jedi encarregado"])["Status"].value_counts()
total
# %%
clones_def_perf=pd.concat([total,proportion],axis=1).reset_index()
# %%
clones_def_perf
# %%
#criando a nossa arvores de decisoes

from sklearn import tree
# %%

features=['Massa(em kilos)','Estatura(cm)','Tempo de existência(em meses)']
target="Status"

x=df[features]
y=df[target]

model=tree.DecisionTreeClassifier()
model.fit(x,y)

# %%
import matplotlib.pyplot as plt
#%%
plt.figure(dpi=400)
tree.plot_tree(model,feature_names=features,class_names=model.classes_,filled=True,max_depth=3)
# %%
df
# %%
