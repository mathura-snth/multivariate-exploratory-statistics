---
title: "Projet SEM"
author: "Mathura SANTHALINGAM (12212867), Tesnime BEN SALEM(12512457), Vidur PARAKARAN(12201663), Hassan CHARAF(12203157)"
output:
  html_document:
    df_print: paged
    keep_md: true
---



N.B. : Toutes les figures sont enregistrées dans le dossier `figures/`.

**Installation** :
À faire une seule fois :
```r
install.packages(c("FactoMineR", "factoextra", "caTools", "e1071","caret", "Rtsne", "rmarkdown"))
```


``` r
library(FactoMineR)  
library(factoextra)
library(caTools)
library(e1071) 
library(caret) 
library(Rtsne)

set.seed(42)
dir.create("figures", showWarnings = FALSE)
couleurs <- c("blue", "orange", "forestgreen", "red", "purple", "yellow")
```


# Étape 0 — Comprendre t-SNE


### QUESTION 1 : Version simple
Chaque observation de notre jeu de données est décrite par 9 variables (un espace à **9 dimensions** donc impossible à représenter directement sur un graphique).
L'objectif est de projeter ces données en **2 dimensions** pour pouvoir les visualiser.

Contrairement à d'autres méthodes, t-SNE ne cherche pas à conserver toutes les distances exactes entre les points. Il cherche à garder **les voisinages locaux** (quels points sont proches les uns des autres) :

1. Dans l'espace de départ à 9 dimensions, l'algorithme mesure la proximité entre les points : il attribue un score de similarité élevé aux points très proches, et très faible aux points éloignés.
2. Il place ensuite tous les points au hasard sur un graphique en 2D.
3. Il déplace progressivement les points en 2D jusqu'à ce que les relations de proximité sur le graphique correspondent le mieux possible à celles de l'espace de départ.

Résultat : les observations qui ont des caractéristiques proches se regroupent en clusters bien visibles sur le graphique.

### QUESTION 2 : Version détaillée (pour un étudiant de M2)
**ACP** réalise une réduction de dimensionnalité **linéaire** : elle opère un changement de base orthonormée pour projeter les données sur les axes maximisant la variance globale, elle échoue dès que les données sont sur une structure courbe ou non linéaire, car les points éloignés peuvent se retrouver superposés après projection orthogonale.

**t-SNE** c'est une méthode **non linéaire** qui ne cherche ni une matrice de projection globale, ni à maximiser la variance, mais à **préserver la topologie locale** (les voisinages) lors du passage de R^D vers R^2

La méthode repose sur trois mécanismes :

1. **Conversion des distances en probabilités de voisinage** : dans l'espace de départ à D dimensions (normalisé pour éviter qu'une variable à forte variance n'écrase les autres), les distances euclidiennes entre paires d'observations sont converties en probabilités conditionnelles : plus deux points sont proches, plus la probabilité qu'ils soient voisins est élevée.
2. **Éviter l'écrasement en 2D** : lors du passage de 9 dimensions à 2 dimensions, l'espace disponible diminue donc pour éviter que les points modérément éloignés ne se superposent tous au centre du graphique, t-SNE utilise en 2D une fonction de décroissance plus lente (loi de Student) qui laisse assez d'espace entre les groupes distincts.
3. **Optimisation itérative** : partant d'une configuration initiale (aléatoire ou issue des deux premières composantes de l'ACP), l'algorithme déplace les points par descente de gradient afin de minimiser l'écart entre les probabilités de voisinage de l'espace d'origine et celles du plan 2D.

### QUESTION 3 : Algorithme
1. Calculer les $p_{ij}$ pour la perplexité choisie
2. Initialiser Y (aléatoirement ou par ACP) et calculer $q_{ij} \propto (1+\|y_i-y_j\|^2)^{-1}$
3.  Minimiser $KL(P\|Q)=\sum_{i\neq j} p_{ij}\log(p_{ij}/q_{ij})$ par descente de gradient
4. Nous utilisons le package R Rtsne

Sur un problème réel, on commence par nettoyer et normaliser les variables, puis on applique t-SNE (Rtsne) pour projeter les observations en 2D afin de visualiser les regroupements par classe en vérifiant leur stabilité sur plusieurs valeurs de perplexité et graines aléatoires

### QUESTION 4 : Avantages et Inconvénients
**Avantages** : facile à paramétrer (principalement via la perplexité), t-SNE démêle les relations non linéaires et préserve finement les voisinages locaux pour révéler des groupes nets là où l'ACP superpose les points.

**Inconvénients** : coûteux en temps de calcul et non paramétrique (impossible de projeter de nouveaux points sans tout recalculer, contrairement à l'ACP), t-SNE produit des graphiques sensibles à la perplexité et à l'initialisation dont ni la taille des amas ni les distances entre groupes ne reflètent les écarts réels.

# Problématique :
**Dans quelle mesure la méthode non linéaire t-SNE permet-elle de projeter en 2D des données complexes de grande dimension comme des morceaux Spotify décrits par 9 caractéristiques audio en préservant mieux les voisinages et la séparation des genres musicaux que des approches classiques comme l'ACP, et quelles sont ses limites ?**


# Étape 1 — choix des données


**Jeu de données** : *Spotify Tracks Dataset* (Kaggle, Maharshi Pandya, 2022),
https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset.

### QUESTIONS 5,6 :
**Données réelles vs données synthétiques** : nous combinons les deux approches. Les **données réelles Spotify** qui reflètent un cas concret pour mesurer objectivement la qualité de la projection grâce aux étiquettes de genre connues (elle donne aussi des variables continues aux échelles hétérogènes donc on peut faire un prétraitement), et le jeu de données **synthétique Swiss Roll** qui sert à montrer la limite de t-SNE sur une structure courbe enroulée

### QUESTION 7 :
- **La quantité** : Après filtrage on a près de 6 000 observations au total ce qui est assez large pour entraîner et évaluer


``` r
nrow(subset(read.csv("dataset.csv"), track_genre %in% c("classical","country","edm","hip-hop","jazz","metal")))
```

```
## [1] 6000
```


**Les 9 variables utilisées** (donc **9 dimensions**) :

| Variable | Signification | Valeurs |
|---|---|---|
| `danceability` | facilité à danser dessus | 0 à 1 |
| `energy` | intensité, activité | 0 à 1 |
| `loudness` | volume moyen | dB (environ −60 à 0) |
| `speechiness` | présence de paroles parlées | 0 à 1 |
| `acousticness` | morceau acoustique (non électronique) | 0 à 1 |
| `instrumentalness` | absence de voix | 0 à 1 |
| `liveness` | enregistré en public | 0 à 1 |
| `valence` | humeur positive / joyeuse | 0 à 1 |
| `tempo` | vitesse | BPM |

#  Étape 2 — Prétraitement

**Prétraitement** :

1. Suppression des lignes incomplètes
2. Sélection de 6 genres contrastés (classical, country, edm, hip-hop, jazz, metal)
3. Suppression des doublons sur track_id
4. Normalisation pour éviter que tempo (~120 BPM) et loudness (~−8 dB) n'écrasent les variables bornées entre 0 et 1 dans le calcul des distances euclidiennes


``` r
spotify <- read.csv("dataset.csv")
str(spotify)
```

```
## 'data.frame':	114000 obs. of  21 variables:
##  $ X               : int  0 1 2 3 4 5 6 7 8 9 ...
##  $ track_id        : chr  "5SuOikwiRyPMVoIQDJUgSV" "4qPNDBW1i3p13qLCt0Ki3A" "1iJBSr7s7jYXzM8EGcbK5b" "6lfxq3CG4xtTiEg7opyCyx" ...
##  $ artists         : chr  "Gen Hoshino" "Ben Woodward" "Ingrid Michaelson;ZAYN" "Kina Grannis" ...
##  $ album_name      : chr  "Comedy" "Ghost (Acoustic)" "To Begin Again" "Crazy Rich Asians (Original Motion Picture Soundtrack)" ...
##  $ track_name      : chr  "Comedy" "Ghost - Acoustic" "To Begin Again" "Can't Help Falling In Love" ...
##  $ popularity      : int  73 55 57 71 82 58 74 80 74 56 ...
##  $ duration_ms     : int  230666 149610 210826 201933 198853 214240 229400 242946 189613 205594 ...
##  $ explicit        : chr  "False" "False" "False" "False" ...
##  $ danceability    : num  0.676 0.42 0.438 0.266 0.618 0.688 0.407 0.703 0.625 0.442 ...
##  $ energy          : num  0.461 0.166 0.359 0.0596 0.443 0.481 0.147 0.444 0.414 0.632 ...
##  $ key             : int  1 1 0 0 2 6 2 11 0 1 ...
##  $ loudness        : num  -6.75 -17.23 -9.73 -18.52 -9.68 ...
##  $ mode            : int  0 1 1 1 1 1 1 1 1 1 ...
##  $ speechiness     : num  0.143 0.0763 0.0557 0.0363 0.0526 0.105 0.0355 0.0417 0.0369 0.0295 ...
##  $ acousticness    : num  0.0322 0.924 0.21 0.905 0.469 0.289 0.857 0.559 0.294 0.426 ...
##  $ instrumentalness: num  1.01e-06 5.56e-06 0.00 7.07e-05 0.00 0.00 2.89e-06 0.00 0.00 4.19e-03 ...
##  $ liveness        : num  0.358 0.101 0.117 0.132 0.0829 0.189 0.0913 0.0973 0.151 0.0735 ...
##  $ valence         : num  0.715 0.267 0.12 0.143 0.167 0.666 0.0765 0.712 0.669 0.196 ...
##  $ tempo           : num  87.9 77.5 76.3 181.7 119.9 ...
##  $ time_signature  : int  4 4 4 3 4 4 3 4 4 4 ...
##  $ track_genre     : chr  "acoustic" "acoustic" "acoustic" "acoustic" ...
```

``` r
head(spotify)
```

<div data-pagedtable="false">
  <script data-pagedtable-source type="application/json">
{"columns":[{"label":[""],"name":["_rn_"],"type":[""],"align":["left"]},{"label":["X"],"name":[1],"type":["int"],"align":["right"]},{"label":["track_id"],"name":[2],"type":["chr"],"align":["left"]},{"label":["artists"],"name":[3],"type":["chr"],"align":["left"]},{"label":["album_name"],"name":[4],"type":["chr"],"align":["left"]},{"label":["track_name"],"name":[5],"type":["chr"],"align":["left"]},{"label":["popularity"],"name":[6],"type":["int"],"align":["right"]},{"label":["duration_ms"],"name":[7],"type":["int"],"align":["right"]},{"label":["explicit"],"name":[8],"type":["chr"],"align":["left"]},{"label":["danceability"],"name":[9],"type":["dbl"],"align":["right"]},{"label":["energy"],"name":[10],"type":["dbl"],"align":["right"]},{"label":["key"],"name":[11],"type":["int"],"align":["right"]},{"label":["loudness"],"name":[12],"type":["dbl"],"align":["right"]},{"label":["mode"],"name":[13],"type":["int"],"align":["right"]},{"label":["speechiness"],"name":[14],"type":["dbl"],"align":["right"]},{"label":["acousticness"],"name":[15],"type":["dbl"],"align":["right"]},{"label":["instrumentalness"],"name":[16],"type":["dbl"],"align":["right"]},{"label":["liveness"],"name":[17],"type":["dbl"],"align":["right"]},{"label":["valence"],"name":[18],"type":["dbl"],"align":["right"]},{"label":["tempo"],"name":[19],"type":["dbl"],"align":["right"]},{"label":["time_signature"],"name":[20],"type":["int"],"align":["right"]},{"label":["track_genre"],"name":[21],"type":["chr"],"align":["left"]}],"data":[{"1":"0","2":"5SuOikwiRyPMVoIQDJUgSV","3":"Gen Hoshino","4":"Comedy","5":"Comedy","6":"73","7":"230666","8":"False","9":"0.676","10":"0.4610","11":"1","12":"-6.746","13":"0","14":"0.1430","15":"0.0322","16":"1.01e-06","17":"0.3580","18":"0.715","19":"87.917","20":"4","21":"acoustic","_rn_":"1"},{"1":"1","2":"4qPNDBW1i3p13qLCt0Ki3A","3":"Ben Woodward","4":"Ghost (Acoustic)","5":"Ghost - Acoustic","6":"55","7":"149610","8":"False","9":"0.420","10":"0.1660","11":"1","12":"-17.235","13":"1","14":"0.0763","15":"0.9240","16":"5.56e-06","17":"0.1010","18":"0.267","19":"77.489","20":"4","21":"acoustic","_rn_":"2"},{"1":"2","2":"1iJBSr7s7jYXzM8EGcbK5b","3":"Ingrid Michaelson;ZAYN","4":"To Begin Again","5":"To Begin Again","6":"57","7":"210826","8":"False","9":"0.438","10":"0.3590","11":"0","12":"-9.734","13":"1","14":"0.0557","15":"0.2100","16":"0.00e+00","17":"0.1170","18":"0.120","19":"76.332","20":"4","21":"acoustic","_rn_":"3"},{"1":"3","2":"6lfxq3CG4xtTiEg7opyCyx","3":"Kina Grannis","4":"Crazy Rich Asians (Original Motion Picture Soundtrack)","5":"Can't Help Falling In Love","6":"71","7":"201933","8":"False","9":"0.266","10":"0.0596","11":"0","12":"-18.515","13":"1","14":"0.0363","15":"0.9050","16":"7.07e-05","17":"0.1320","18":"0.143","19":"181.740","20":"3","21":"acoustic","_rn_":"4"},{"1":"4","2":"5vjLSffimiIP26QG5WcN2K","3":"Chord Overstreet","4":"Hold On","5":"Hold On","6":"82","7":"198853","8":"False","9":"0.618","10":"0.4430","11":"2","12":"-9.681","13":"1","14":"0.0526","15":"0.4690","16":"0.00e+00","17":"0.0829","18":"0.167","19":"119.949","20":"4","21":"acoustic","_rn_":"5"},{"1":"5","2":"01MVOl9KtVTNfFiBU9I7dc","3":"Tyrone Wells","4":"Days I Will Remember","5":"Days I Will Remember","6":"58","7":"214240","8":"False","9":"0.688","10":"0.4810","11":"6","12":"-8.807","13":"1","14":"0.1050","15":"0.2890","16":"0.00e+00","17":"0.1890","18":"0.666","19":"98.017","20":"4","21":"acoustic","_rn_":"6"}],"options":{"columns":{"min":{},"max":[10]},"rows":{"min":[10],"max":[10]},"pages":{}}}
  </script>
</div>

``` r
summary(spotify)
```

```
##        X               track_id           artists           album_name    
##  Min.   :     0   Length   :114000   Length   :114000   Length   :114000  
##  1st Qu.: 28500   N.unique : 89741   N.unique : 31438   N.unique : 46590  
##  Median : 57000   N.blank  :     0   N.blank  :     1   N.blank  :     1  
##  Mean   : 57000   Min.nchar:    22   Min.nchar:     0   Min.nchar:     0  
##  3rd Qu.: 85499   Max.nchar:    22   Max.nchar:   513   Max.nchar:   243  
##  Max.   :113999                                                           
##      track_name       popularity      duration_ms           explicit     
##  Length   :114000   Min.   :  0.00   Min.   :      0   Length   :114000  
##  N.unique : 73609   1st Qu.: 17.00   1st Qu.: 174066   N.unique :     2  
##  N.blank  :     1   Median : 35.00   Median : 212906   N.blank  :     0  
##  Min.nchar:     0   Mean   : 33.24   Mean   : 228029   Min.nchar:     4  
##  Max.nchar:   511   3rd Qu.: 50.00   3rd Qu.: 261506   Max.nchar:     5  
##                     Max.   :100.00   Max.   :5237295                     
##   danceability        energy            key            loudness      
##  Min.   :0.0000   Min.   :0.0000   Min.   : 0.000   Min.   :-49.531  
##  1st Qu.:0.4560   1st Qu.:0.4720   1st Qu.: 2.000   1st Qu.:-10.013  
##  Median :0.5800   Median :0.6850   Median : 5.000   Median : -7.004  
##  Mean   :0.5668   Mean   :0.6414   Mean   : 5.309   Mean   : -8.259  
##  3rd Qu.:0.6950   3rd Qu.:0.8540   3rd Qu.: 8.000   3rd Qu.: -5.003  
##  Max.   :0.9850   Max.   :1.0000   Max.   :11.000   Max.   :  4.532  
##       mode         speechiness       acousticness    instrumentalness  
##  Min.   :0.0000   Min.   :0.00000   Min.   :0.0000   Min.   :0.00e+00  
##  1st Qu.:0.0000   1st Qu.:0.03590   1st Qu.:0.0169   1st Qu.:0.00e+00  
##  Median :1.0000   Median :0.04890   Median :0.1690   Median :4.16e-05  
##  Mean   :0.6376   Mean   :0.08465   Mean   :0.3149   Mean   :1.56e-01  
##  3rd Qu.:1.0000   3rd Qu.:0.08450   3rd Qu.:0.5980   3rd Qu.:4.90e-02  
##  Max.   :1.0000   Max.   :0.96500   Max.   :0.9960   Max.   :1.00e+00  
##     liveness         valence           tempo        time_signature 
##  Min.   :0.0000   Min.   :0.0000   Min.   :  0.00   Min.   :0.000  
##  1st Qu.:0.0980   1st Qu.:0.2600   1st Qu.: 99.22   1st Qu.:4.000  
##  Median :0.1320   Median :0.4640   Median :122.02   Median :4.000  
##  Mean   :0.2136   Mean   :0.4741   Mean   :122.15   Mean   :3.904  
##  3rd Qu.:0.2730   3rd Qu.:0.6830   3rd Qu.:140.07   3rd Qu.:4.000  
##  Max.   :1.0000   Max.   :0.9950   Max.   :243.37   Max.   :5.000  
##     track_genre    
##  Length   :114000  
##  N.unique :   114  
##  N.blank  :     0  
##  Min.nchar:     3  
##  Max.nchar:    17  
## 
```

``` r
head(unique(spotify$track_genre), 15)
```

```
##  [1] "acoustic"      "afrobeat"      "alt-rock"      "alternative"  
##  [5] "ambient"       "anime"         "black-metal"   "bluegrass"    
##  [9] "blues"         "brazil"        "breakbeat"     "british"      
## [13] "cantopop"      "chicago-house" "children"
```

``` r
variables <- c("danceability", "energy", "loudness", "speechiness", "acousticness",
               "instrumentalness", "liveness", "valence", "tempo")

genres <- c("classical", "country", "edm", "hip-hop", "jazz", "metal")

sum(!complete.cases(spotify))
```

```
## [1] 0
```

``` r
spotify <- na.omit(spotify)

spotify <- subset(spotify, track_genre %in% genres)

dup <- spotify$track_id[duplicated(spotify$track_id)]
spotify <- spotify[!spotify$track_id %in% dup, ]

# Separation directe des variables explicatives X et de la cible y (sans tirage au sort)
X <- spotify[, variables]

y <- factor(spotify$track_genre)

dim(X)
```

```
## [1] 5772    9
```

``` r
table(y)
```

```
## y
## classical   country       edm   hip-hop      jazz     metal 
##       850       994       980       976       988       984
```

``` r
# Exploration visuelle des variables par genre 
par(mfrow = c(3, 3))
for (v in variables) {
  boxplot(X[, v] ~ y, col = couleurs, main = v, xlab = "", ylab = v, outline = FALSE)
}
```

![](figures/unnamed-chunk-3-1.png)<!-- -->

``` r
X_scaled <- scale(X)
```
**Interprétation :** les boîtes à moustaches montrent que certaines variables séparent bien certains genres comme `acousticness` et `instrumentalness` pour le classique (et le jazz) ou `speechiness` pour le hip-hop. Mais d'autres (`liveness`, `valence`, `tempo`) se chevauchent entre tous les styles. Elles confirment aussi l'écart d'échelle entre variables (ex. `loudness` et `tempo` face aux ratios bornés entre 0 et 1) d'où lma nécessité de la normalisation avant la réduction de dimension


# Étape 3 - Implémentation méthode t-SNE


### QUESTION 8 : Mise en œuvre ou implémentation existante
Nous utilisons l'implémentation optimisée du package R Rtsne (qui repose sur l'algorithme accéléré Barnes-Hut)

### QUESTION 9 : Méthodes comparées
Nous comparons t-SNE à l'ACP et à Feature Selection

### QUESTION 10 : Implémentation des méthodes
Methode 1 : ACP

``` r
t0 <- Sys.time()
res_pca <- PCA(X_scaled, scale.unit = TRUE, graph = FALSE)

Y_pca <- as.data.frame(res_pca$ind$coord[, 1:2])
colnames(Y_pca) <- c("Dim1", "Dim2")
temps_pca <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

print(fviz_eig(res_pca, ncp = 9, addlabels = TRUE))
```

![](figures/unnamed-chunk-4-1.png)<!-- -->

``` r
fviz_pca_var(res_pca)
```

![](figures/unnamed-chunk-4-2.png)<!-- -->

``` r
#fviz_contrib(res_pca, choice = "var", axes = 1)
#fviz_contrib(res_pca, choice = "var", axes = 2)
```

Methode 2 : Feature Selection 

``` r
t0 <- Sys.time()
Y_fs <- as.data.frame(X_scaled[, c("energy", "danceability")])
colnames(Y_fs) <- c("Dim1", "Dim2")
temps_fs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
```

Methode 3 : t-SNE

``` r
set.seed(42)
t0 <- Sys.time()
res_tsne <- Rtsne(X_scaled, dims = 2, pca = FALSE, check_duplicates = FALSE)
Y_tsne <- as.data.frame(res_tsne$Y)
colnames(Y_tsne) <- c("Dim1", "Dim2")
temps_tsne <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
```

Illustration : 

``` r
par(mfrow = c(1, 3))
plot(Y_pca$Dim1, Y_pca$Dim2, col = couleurs[y], pch = 16, cex = 0.7,
     main = "ACP", xlab = "Dim 1", ylab = "Dim 2")
legend("topright", legend = levels(y), col = couleurs, pch = 16, cex = 1.1)

plot(Y_fs$Dim1, Y_fs$Dim2, col = couleurs[y], pch = 16, cex = 0.7,
     main = "Feature Selection", xlab = "Dim 1", ylab = "Dim 2")
legend("topright", legend = levels(y), col = couleurs, pch = 16, cex = 1.1)

plot(Y_tsne$Dim1, Y_tsne$Dim2, col = couleurs[y], pch = 16, cex = 0.7,
     main = "t-SNE (perplexite = 30)", xlab = "Dim 1", ylab = "Dim 2")
legend("topright", legend = levels(y), col = couleurs, pch = 16, cex = 1.1)
```

![](figures/Comparaison_des_projections-1.png)<!-- -->
**Interprétation :**
L'**ACP** et la **Feature Selection** ont un gradient continu opposant les morceaux calmes/acoustiques à gauche (**classical**, puis **jazz**) aux genres plus énergiques à droite (**metal**, **hip-hop**, **edm**). Mais cette projection linéaire écrase et superpose les classes au centre rendant les frontières entre styles très floues


# Étape 4 — Évaluation


### QUESTION 11 : Cadre d'évaluation (framework)
Pour mesurer la quantité d'information discriminante gardée lors du passage de 9D à 2D, nous évaluons les projections via une tâche de **classification supervisée** comme dans le TP4 du cours de SEM. Après un découpage stratifié identique pour toutes les méthodes, un classifieur **SVM** est entraîné sur les coordonnées 2D de chaque méthode et comparé à une **référence** entraînée sur les 9 variables standardisées d'origine.

### QUESTION 12 : Critères d'évaluation
Nous retenons 3 indicateurs :
  * **L'Accuracy** : le taux global de morceaux bien classés sur l'échantillon test
  * **Le F1-score moyen (macro)** : la moyenne des F1-scores par genre, qui équilibre précision et rappel pour chaque classe
  * **Le temps de calcul** (en secondes) : pour mesurer le coût algorithmique de chaque projection


``` r
set.seed(42)
split <- sample.split(y, SplitRatio = 0.8)

evaluer_svm <- function(donnees_X, cible_y, vecteur_split) {
  df <- data.frame(donnees_X, Genre = cible_y)
  nb_col <- ncol(df)
  
  train_set <- subset(df, vecteur_split == TRUE)
  test_set  <- subset(df, vecteur_split == FALSE)
  
  modele <- svm(x = train_set[, 1:(nb_col - 1)],
                y = train_set[, nb_col])
  
  y_pred <- predict(modele, newdata = test_set[, 1:(nb_col - 1)])
  
  res_cm <- confusionMatrix(data = y_pred,
                            reference = test_set[, nb_col])
  
  acc <- as.numeric(res_cm$overall["Accuracy"])
  f1_moyen <- mean(res_cm$byClass[, "F1"], na.rm = TRUE)
  return(c(Accuracy = acc, F1_score = f1_moyen))
}

score_orig <- evaluer_svm(X_scaled, y, split)
score_pca  <- evaluer_svm(Y_pca, y, split)
score_fs <- evaluer_svm(Y_fs, y, split)
score_tsne <- evaluer_svm(Y_tsne, y, split)

resultats_comparaison <- rbind(
  Original_9D = c(score_orig, Temps_sec = 0),
  ACP_2D      = c(score_pca,  Temps_sec = temps_pca),
  FS_2D       = c(score_fs, Temps_sec = temps_fs),
  tSNE_2D     = c(score_tsne, Temps_sec = temps_tsne)
)
knitr::kable(round(resultats_comparaison, 3))
```



|            | Accuracy| F1_score| Temps_sec|
|:-----------|--------:|--------:|---------:|
|Original_9D |    0.686|    0.691|     0.000|
|ACP_2D      |    0.549|    0.550|     0.057|
|FS_2D       |    0.535|    0.530|     0.004|
|tSNE_2D     |    0.551|    0.547|    14.799|

**Interprétation :**
Le passage de 9D (`Original_9D` : **0,686** d'Accuracy) à 2D entraîne une perte d'information attendue. En 2D, **t-SNE** (**0,551** d'Accuracy, **0,547** de F1) et l'**ACP** (**0,549** et **0,550**) obtiennent des scores quasi identiques, mais t-SNE est beaucoup plus lent (**14,73 s** contre **0,06 s**), confirmant que son intérêt réside dans la visualisation des voisinages locaux plutôt que dans le prétraitement avant classification


# Étape 5 — Effet de la perplexité


La perplexite correspond à peu près au **nombre de voisins** que chaque point a, elle règle la taille du voisinage local pris en compte par t-SNE :

- trop petite : t-SNE ne voit que des voisins très proches, les groupes éclatent en petits paquets
- trop grande : t-SNE regarde trop loin, les groupes se rapprochent


``` r
perplexites <- c(5, 30, 100)
scores_perp <- data.frame()

par(mfrow = c(1, 3))
for (p in perplexites) {
  set.seed(42)
  
  res_tsne <- Rtsne(X_scaled, dims = 2, perplexity = p, pca = FALSE, check_duplicates = FALSE)
  Y_p <- as.data.frame(res_tsne$Y)
  
  colnames(Y_p) <- c("Dim1", "Dim2")
  
  sc <- evaluer_svm(Y_p, y, split)
  scores_perp <- rbind(scores_perp, data.frame(Perplexite = p, Accuracy = sc["Accuracy"], F1_score = sc["F1_score"]))
  
  plot(Y_p$Dim1, Y_p$Dim2, col = couleurs[y], pch = 16, cex = 0.7,
       main = paste("t-SNE perplexite =", p), xlab = "Dim 1", ylab = "Dim 2")
  legend("topright", legend = levels(y), col = couleurs, pch = 16)
}
```

![](figures/perplexite-1.png)<!-- -->

``` r
knitr::kable(round(scores_perp, 3), row.names = FALSE, caption = "Scores SVM selon la perplexité")
```



Table: Scores SVM selon la perplexité

| Perplexite| Accuracy| F1_score|
|----------:|--------:|--------:|
|          5|    0.542|    0.539|
|         30|    0.551|    0.547|
|        100|    0.562|    0.559|
**Interprétation :**
Quand la perplexité augmente (de 5 à 100), la structure globale des genres devient plus cohérente et les scores SVM progressent régulièrement (l'Accuracy passe de **0,542** à **0,562** et le F1-score de **0,539** à **0,559**). Sur un jeu de 6 000 morceaux, une perplexité faible (5) divise les genres en trop petits groupes, mais une perplexité plus élevée (30 à 100) stabilise les voisinages et facilite la séparation par le classifieur.

# Étape 6 - Reproductibilité des expériences


### QUESTION 13 : Reproductibilité
L'échantillon d'apprentissage/test et les initialisations aléatoires sont figés à l'aide d'une graine fixe (`set.seed(42)`).
Et t-SNE etant initialise aleatoirement, on verifie si les performances restent stables quand on change la graine aleatoire (set.seed).


``` r
graines <- c(1, 2, 3)
scores_repro <- data.frame()

par(mfrow = c(1, 3))
for (g in graines) {
  set.seed(g)
  
  res_tsne <- Rtsne(X_scaled, dims = 2, pca = FALSE, check_duplicates = FALSE)
  Y_g <- as.data.frame(res_tsne$Y)
  
  colnames(Y_g) <- c("Dim1", "Dim2")
  
  sc <- evaluer_svm(Y_g, y, split)
  scores_repro <- rbind(scores_repro, data.frame(Graine = g, Accuracy = sc["Accuracy"], F1_score = sc["F1_score"]))
  
  plot(Y_g$Dim1, Y_g$Dim2, col = couleurs[y], pch = 16, cex = 0.7,
       main = paste("t-SNE graine =", g), xlab = "Dim 1", ylab = "Dim 2")
  if (g == 3) legend("topright", legend = levels(y), col = couleurs, pch = 16, cex = 0.9)
}
```

![](figures/unnamed-chunk-8-1.png)<!-- -->

``` r
knitr::kable(round(scores_repro, 3), row.names = FALSE, caption = "Stabilité des scores sur 3 graines")
```



Table: Stabilité des scores sur 3 graines

| Graine| Accuracy| F1_score|
|------:|--------:|--------:|
|      1|    0.559|    0.556|
|      2|    0.551|    0.549|
|      3|    0.557|    0.556|

``` r
cat(sprintf("Accuracy moyenne : %.3f (écart-type = %.4f)\n",
            mean(scores_repro$Accuracy), sd(scores_repro$Accuracy)))
```

```
## Accuracy moyenne : 0.556 (écart-type = 0.0044)
```
**Interprétation :** bien que la disposition spatiale des clusters (rotations, symétries) change visuellement d'une graine à l'autre, les scores restent très stables donc la structure de voisinage préservée par t-SNE est robuste comparée à l'initialisation aléatoire.


# Étape 7 - Limite de t-SNE sur une structure courbe (Swiss Roll)


En complément des données réelles Spotify, nous utilisons le jeu de données synthétique Swiss Roll (swiss_roll.csv, 3 dimensions enroulées en spirale, découpées en 6 bandes ordonnées) pour illustrer visuellement la capacité — et les limites — de t-SNE à dérouler une variété non linéaire courbe.


``` r
swiss_roll <- read.csv("swiss_roll.csv", header = TRUE)
dim(swiss_roll)
```

```
## [1] 250   4
```

``` r
X_sr <- scale(swiss_roll[, c("f0", "f1", "f2")])
position_spirale <- swiss_roll[, 4]
y_sr <- cut(position_spirale, breaks = 6,
            labels = c("Bande 1", "Bande 2", "Bande 3", "Bande 4", "Bande 5", "Bande 6"))

set.seed(42)
res_tsne_sr <- Rtsne(X_sr, dims = 2, perplexity = 15, pca = FALSE, check_duplicates = FALSE)
Y_tsne_sr <- as.data.frame(res_tsne_sr$Y)
colnames(Y_tsne_sr) <- c("Dim1", "Dim2")

couleurs_sr <- c("blue", "orange", "forestgreen", "red", "purple", "darkturquoise")

par(mfrow = c(1, 1))
plot(Y_tsne_sr$Dim1, Y_tsne_sr$Dim2, col = couleurs_sr[y_sr], pch = 16, cex = 1.2,
     main = "t-SNE sur Swiss Roll (perplexité = 15)", xlab = "Dim 1", ylab = "Dim 2")
legend("topright", legend = levels(y_sr), col = couleurs_sr, pch = 16, cex = 0.9)
```

![](figures/swiss-1.png)<!-- -->
**Interprétation :** il échoue à dérouler le Swiss Roll en un ruban continu et ordonné : en privilégiant uniquement les voisinages immédiats, t-SNE déchire et déforme la géométrie globale d'une variété courbe continue



# Conclusions


**1. Performance de t-SNE par rapport aux autres méthodes**

En passant de 9D à 2D, t-SNE obtient des performances de classification quasi identiques à celles de l'ACP (0,551 d'Accuracy et 0,547 de F1-score contre 0,549 et 0,550 pour l'ACP, et 0,535 pour la Feature Selection), pour un temps de calcul supérieur (14,73 s contre 0,06 s). Si t-SNE offre une meilleure lisibilité visuelle des voisinages locaux, il n'apporte pas de gain discriminant global face à une projection linéaire sur ces données audio.

**2. Avantages et cas d'usage de t-SNE**

- Visualisation exploratoire de données de grande dimension (audio, génomique, embeddings NLP/vision) lorsque la structure est non linéaire.
- Préservation fine des voisinages locaux : révèle des sous-groupes que les projections linéaires comme l'ACP écrasent.

**3. Inconvénients et limites**

- Coût de calcul : 14,73 s pour t-SNE contre 0,06 s pour l'ACP.
- Non-paramétrique : impossible de projeter un nouveau morceau sur la carte sans relancer tout l'algorithme.
- Interprétation géométrique délicate : les tailles des amas et les distances inter-amas en 2D ne reflètent pas les variances ou distances réelles en 9D (comme le montre également la déformation des bandes sur le Swiss Roll).
- Sensibilité aux hyperparamètres : le rendu dépend beaucoup de la perplexité et de l'initialisation aléatoire même si les scores quantitatifs restent stables.

**4. Ce que nous avons appris**

- **Ne pas se fier uniquement au visuel** : une projection 2D peut paraître bien séparée à l'œil tout en fragmentant la structure globale ou en n'offrant pas de meilleur pouvoir discriminant qu'une ACP.
- **Rigoureusement calibrer le protocole** : l'échelle des variables, le choix de la perplexité et la vérification de la stabilité sur plusieurs graines sont indispensables pour tirer des conclusions fiables.
- **Choisir l'outil selon l'objectif** : t-SNE est un excellent outil d'exploration visuelle des voisinages locaux, mais l'ACP reste préférable dès que l'on recherche rapidité, reproductibilité déterministe et prétraitement avant classification.
