#%%
import pandas as pd

df=pd.read_excel("data/dados_cerveja.xlsx")
# %%

df.head()

# %%

features= ["temperatura",
           "copo","espuma","cor"]

target="classe"

x=df[features]
y=df[target]
# %%

from sklearn import tree

model=tree.DecisionTreeClassifier()

model.fit(x,y)
# %%
#para o sklearn todas as variavaei precisam ser do tipo numerico

df
# %%
#para resolver este probelma transformamos as variaveis para 
#o tipo dummy

#1-> mud    1-sim
#2-> pint   0-nao

x=x.replace({
    "mud":1,"pint":2,
    "sim":1,"não":0,
    "clara":0,"escura":1
})

# %%
model.fit(x,y)

# %%
import matplotlib.pyplot as plt

plt.figure(dpi=400)
tree.plot_tree(model,feature_names=features,class_names=model.classes_,filled=True)

# %%
model.predict([[-5,1,0,1]])
# %%
