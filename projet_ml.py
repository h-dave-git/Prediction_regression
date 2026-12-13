#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 17:32:56 2026

@author: hdave
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import RandomizedSearchCV

#encodage utf-8 , séparateur = ';' , dtypes = int64 , str , float64 , et object
df = pd.read_csv ( "fr-esr-insertion_professionnelle-master.csv" , sep = ";" , encoding = "utf-8" )

df = df.drop(columns = [ 'remarque' , 'etablissementactuel' , 'taux_d_emploi_salarie_en_france'] )



df ["femmes"] = df["femmes"].replace("ns", np.nan)
df ["femmes"] = df["femmes"].replace("nd", np.nan)
df ["femmes"] = df["femmes"].replace(".", np.nan)


#variables utilisées pour les régressions :
colonnes_regression = [ "taux_dinsertion" , 
"de_diplomes_boursiers" , "femmes" ,
"taux_de_chomage_regional" , "salaire_net_mensuel_median_regional" , 
"salaire_net_median_des_emplois_a_temps_plein"]


#préparation du df dédié aux statistiques descriptives

# Explications : "colonnes_stats" contient "colonnes_regression"
# On a besoin de variables supplémentaires pour produire les statistiques descriptives

colonnes_stats = colonnes_regression
colonnes_stats.append ( "emplois_stables" )
colonnes_stats.append ( "emplois_cadre_ou_professions_intermediaires" )
colonnes_stats.append ( "salaire_brut_annuel_estime" )
df_stats = df.copy()


for col in colonnes_stats :
    df_stats [col] = ( df_stats [col].astype("string").str.replace(" ", "", regex=False).str.replace("\u00a0", "", regex=False).str.replace(",", ".", regex=False))
    df_stats [col] = pd.to_numeric(df_stats [col], errors="coerce")

df_stats = df_stats.dropna ( subset=colonnes_stats )




#préparation du df dédié aux régressions :   
df_regression = df.copy()

for col in colonnes_regression :
    df_regression [col] = ( df_regression [col].astype("string").str.replace(" ", "", regex=False).str.replace("\u00a0", "", regex=False).str.replace(",", ".", regex=False))
    df_regression [col] = pd.to_numeric(df_regression [col], errors="coerce")

df_regression = df_regression.dropna ( subset=colonnes_regression )



##################################################################################################################
##################################################################################################################

# On a désormais 1 data frame prêt pour des statistiques descriptives
# et 1 data frame pour faire des régressions linéaires (multiple , Ridge)
#et gradient boosting

##################################################################################################################
##################################################################################################################


#Production des statistiques descriptives à l'échelle nationale :

correl1 = df_regression ["femmes"].corr(df_regression ["taux_dinsertion"], method="spearman")
print("Corrélation femmes / taux d'insertion : ", correl1)

correl2 = df_regression["femmes"].corr(df_regression[ "salaire_net_mensuel_median_regional" ], method="spearman")
print("Corrélation femmes / salaire net mensuel médian régional : ", correl2)

correl3 = df_regression["femmes"].corr(df_regression[ "emplois_cadre_ou_professions_intermediaires" ], method="spearman")
print("Corrélation femmes / emplois cadres ou professions intermédiaires : ", correl3)



################################################################################################################################################
#PHASE 1 : Statistiques descriptives par académie :
################################################################################################################################################



# Liste des académies à traiter :
    
academies = [  'Strasbourg', 'Nice', 'Aix-Marseille', 'Poitiers', 'Dijon',
    'Rennes', 'Montpellier', 'Nantes', 'Amiens', 'Versailles',
    'Créteil', 'Corse', 'Bordeaux', 'Orléans-Tours', 'Lyon',
    'Nancy-Metz', 'Besançon', 'Toulouse', 'Lille',
    'Clermont-Ferrand', 'Grenoble', 'Reims', 'Paris',
    'Normandie', 'Limoges', 'Guadeloupe', 'Guyane',
    'La Réunion', 'Polynésie Française' ]


# Dictionnaire pour conserver les DataFrames de chaque académie
df_par_academie = {}

# Dictionnaire pour conserver les résultats (=les corrélations)
resultats = {}


# Traitement de chaque académie
for academie in academies:

    # Création du Df correspondant à l'académie
    df_academie = df_stats[ df_regression["academie"].str.contains( academie, case=False, na=False )].copy()


    # Uniformisation des données régionales
    #(on prend la moyenne de la valeur car il y avait de légères variations)
    colonnes_regionales = [ "taux_de_chomage_regional", 
                           "salaire_net_mensuel_median_regional" ]

    for col in colonnes_regionales:
        df_academie[col] = df_academie[col].mean()


    # Suppression des lignes contenant des NaN dans "colonnes_regionales"
    df_academie = df_academie.dropna(subset=colonnes_regionales)


    # Taille après nettoyage
    taille_echantillon = df_academie.shape[0]

    

    print("\n------------------------------------")
    print("ACADÉMIE :", academie)
    print("------------------------------------")



    # Corrélations de Spearman
    correl4 = df_academie["taux_dinsertion"].corr(
        df_academie["femmes"], method="spearman"
    )
    print("Corrélation femmes / taux d'insertion :", correl4)


    correl5 = df_academie["emplois_cadre_ou_professions_intermediaires"].corr(
        df_academie["femmes"], method="spearman" )
    print("Corrélation femmes / taux d'emploi cadres - professions intermédiaires :", correl5)


    correl6 = df_academie["emplois_stables"].corr(
        df_academie["femmes"], method="spearman"
    )
    print("Corrélation femmes / emplois stables :", correl6)


    # Conservation du DataFrame nettoyé
    df_par_academie[academie] = df_academie


    # Conservation des résultats statistiques
    resultats[academie] = {
        "correl_femmes_insertion": correl4,
        "correl_femmes_cadres": correl5,
        "correl_femmes_emplois_stables": correl6
    }



# GRAPHIQUE 1 : Taux d'insertion de la formation en fonction du taux de femmes
#dans la formation
plt.figure(figsize=(10, 6))

plt.scatter(
    df_stats["femmes"],
    df_stats["taux_dinsertion"], color = "orange" ,
    alpha=0.6,
    s=15
)

plt.xlim(0, 100)
plt.ylim(0, 100)

plt.xlabel("Taux de femmes dans la formation")
plt.ylabel("Taux d'insertion de la formation")
plt.title("Evolution du taux d'insertion en fonction du taux de femmes dans la formation")

plt.grid(True)


# GRAPHIQUE 2 : Taux de femmes et salaire annuel brut estimé

plt.figure(figsize=(10, 6))

plt.scatter(
    df_stats["femmes"],
    df_stats["salaire_brut_annuel_estime"], color = 'blue' ,
    alpha=0.6,
    s=15
)

plt.xlim(0, 100)
plt.ylim ( 0 , 50000)
plt.xlabel("Taux de femmes dans la formation")
plt.ylabel("Salaire annuel brut estimé de la formation")
plt.title("Evolution du salaire annuel brut estimé en fonction du taux de femmes dans la formation")

plt.grid(True)
plt.show()


#############################################################################################################################
#############################################################################################################################
#Phase 2 : régression linéaire multiple :
#############################################################################################################################
#############################################################################################################################
   

X = df_regression [["taux_dinsertion", "de_diplomes_boursiers" , 
"taux_de_chomage_regional" , "salaire_net_mensuel_median_regional" , "femmes"]].copy()

y = df_regression ["salaire_net_median_des_emplois_a_temps_plein"].copy()


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()

# Entraînement
model.fit(X_train, y_train)


# Constante (intercept)
print("Intercept :", model.intercept_)

# Coefficients des variables explicatives
coefficients = pd.DataFrame({
    "Variable": X.columns,
    "Coefficient": model.coef_
})

print(coefficients)

y_pred = model.predict(X_test)


comparaison = pd.DataFrame({
    "Valeur réelle": y_test,
    "Valeur prédite": y_pred
})

print(comparaison)



# Coefficient de détermination
r2 = r2_score(y_test, y_pred)

# Erreur quadratique moyenne
mse = mean_squared_error(y_test, y_pred)

# Erreur absolue moyenne
mae = mean_absolute_error(y_test, y_pred)

print("R² :", r2)
print("MSE :", mse)
print("MAE :", mae)



plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred , alpha =0.4)

plt.xlabel("Valeurs réelles des salaires nets médian des emplois à temps plein ")
plt.ylabel("Valeurs prédites des salaires nets médians des emplois à temps plein")
plt.title("Valeurs réelles vs prédictions")

# Droite idéale
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red"
)

plt.show()



#############################################################################################################################
#############################################################################################################################
#Phase 3 : régression Ridge :
#############################################################################################################################
#############################################################################################################################

# Construction du pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("ridge", Ridge())
])

# Valeurs de lambda à tester
parametres = {
    "ridge__alpha": np.logspace(-4, 4, 100)
}

# Validation croisée
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=parametres,
    cv=5,
    scoring="neg_mean_squared_error"
)

# Entraînement
grid_search.fit(X_train, y_train)

# Meilleur modèle
ridge_model = grid_search.best_estimator_

# Meilleur lambda
print("Meilleur lambda :", grid_search.best_params_["ridge__alpha"])

# Coefficients standardisés
ridge_coefficients = ridge_model.named_steps["ridge"].coef_

coefficients = pd.DataFrame({
    "Variable": X.columns,
    "Coefficient Ridge": ridge_coefficients
})

print(coefficients)

# Constante
print("Intercept :", ridge_model.named_steps["ridge"].intercept_)

# Prédictions sur les données de test
y_pred_ridge = ridge_model.predict(X_test)

# Tableau de comparaison
comparaison_ridge = pd.DataFrame({
    "Valeur réelle": y_test,
    "Valeur prédite Ridge": y_pred_ridge
})

print(comparaison_ridge)

# Indicateurs de performance
r2_ridge = r2_score(y_test, y_pred_ridge)

mse_ridge = mean_squared_error(y_test, y_pred_ridge)

mae_ridge = mean_absolute_error(y_test, y_pred_ridge)

print("R² Ridge :", r2_ridge)
print("MSE Ridge :", mse_ridge)
print("MAE Ridge :", mae_ridge)


plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred_ridge, alpha=0.4)

plt.xlabel("Valeurs réelles des salaires nets médians")
plt.ylabel("Valeurs prédites par Ridge")

plt.title("Régression Ridge : valeurs réelles vs prédictions")

# Droite idéale
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red"
)

plt.show()



#############################################################################################################################
#############################################################################################################################
#Phase 4 : Gradient Boosting :
#############################################################################################################################
#############################################################################################################################


parametres = {
    "n_estimators": [100, 200, 300, 500],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "max_depth": [1, 2, 3, 4],
    "min_samples_leaf": [5, 10, 20, 30],
    "loss": [
        "squared_error",
        "absolute_error",
        "huber"
    ]
}


gb = GradientBoostingRegressor(random_state=42)

recherche = RandomizedSearchCV(
    estimator=gb,
    param_distributions=parametres,
    n_iter=50,
    cv=5,
    scoring="neg_mean_absolute_error",
    random_state=42,
    n_jobs=-1
)

recherche.fit(X_train, y_train)

print("Meilleurs paramètres :")
print(recherche.best_params_)

print("Meilleur score de validation :")
print(-recherche.best_score_)

# Récupération du meilleur modèle
best_gb = recherche.best_estimator_

# Prédictions sur les données de test
y_pred_gb = best_gb.predict(X_test)

# Évaluation
print("R² :", r2_score(y_test, y_pred_gb))
print("MSE :", mean_squared_error(y_test, y_pred_gb))
print("MAE :", mean_absolute_error(y_test, y_pred_gb))


plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred_gb, alpha=0.4)

plt.xlabel("Valeurs réelles des salaires nets médians")
plt.ylabel("Valeurs prédites par le gradient boosting")

plt.title("Gradient Boosting : valeurs réelles vs prédictions")

# Droite idéale
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red"
)

plt.show()

comparaison_modeles = pd.DataFrame({
    "Indicateur": ["R²", "MSE", "MAE"],
    "Régression linéaire classique": [
        r2,
        mse,
        mae
    ],
    "Régression Ridge": [
        r2_ridge,
        mse_ridge,
        mae_ridge
    ] , "Gradient Boosting" : [r2_score(y_test, y_pred_gb)
    , mean_squared_error(y_test, y_pred_gb)
    , mean_absolute_error(y_test, y_pred_gb)]
})

print(comparaison_modeles)

comparaison_gradient_boosting = pd.DataFrame({
    "Valeur réelle": y_test,
    "Valeur prédite Ridge": y_pred_gb
})