# ==============================================================================
# PROJET : REDUCTION DE DIMENSIONNALITE AVEC t-SNE (APPLICATION SPOTIFY)
# Script R pur (inspire des methodes vues en TP1, TP2, TP3 et TP4)
# ==============================================================================

# ------------------------------------------------------------------------------
# ETAPE 0 :  PACKAGES ET CONFIGURATION
# ------------------------------------------------------------------------------
# Packages deja vus en TP :
library(FactoMineR)  # TP3 : Analyse en Composantes Principales (PCA)
library(factoextra)  # TP3 : Visualisation de l'ACP (fviz_eig, fviz_pca_ind)
library(caTools)     # TP4 : Separation train / test (sample.split)
library(e1071)       # TP4 : Modele de classification SVM
library(caret)       # TP4 : Matrice de confusion et metriques (Accuracy, F1)

# [HORS TP - RAISON] : Package obligatoire pour executer l'algorithme t-SNE,
# qui est le sujet du projet et n'existe pas dans R de base ni dans FactoMineR.
library(Rtsne)

# [HORS TP - RAISON] : Fixe la graine aleatoire pour rendre l'echantillonnage
# et l'algorithme t-SNE reproductibles (consigne du projet).
set.seed(42)

# [HORS TP - RAISON] : Cree un dossier pour sauvegarder automatiquement les
# graphiques destines au PowerPoint et au poster A0 (livrables du projet).
dir.create("figures", showWarnings = FALSE)

# Palette simple de 6 couleurs pour les graphiques
couleurs <- c("blue", "orange", "forestgreen", "red", "purple", "yellow")

# ==============================================================================
# ETAPE 1 : CHARGEMENT ET PRETRAITEMENT DES DONNEES REELLES (SPOTIFY)
# ==============================================================================
# Chargement du fichier CSV (vu en TP1 et TP4)
spotify <- read.csv("dataset.csv")
str(spotify)
head(spotify)
summary(spotify)
unique(spotify$track_genre)

# Selection des 9 variables audio quantitatives et de 6 genres contrastes
variables <- c("danceability", "energy", "loudness", "speechiness", "acousticness",
               "instrumentalness", "liveness", "valence", "tempo")

genres <- c("classical", "country", "edm", "hip-hop", "jazz", "metal")

# Nettoyage des valeurs manquantes (vu en TP4)
sum(!complete.cases(spotify))
spotify <- na.omit(spotify)

# Filtrage sur les 6 genres choisis (subset vu en TP1)
spotify <- subset(spotify, track_genre %in% genres)

# [HORS TP - RAISON] : Un meme morceau peut apparaitre dans plusieurs genres
# dans le dataset Spotify. !duplicated() evite d'avoir des points identiques
# (ce qui fait planter t-SNE sans check_duplicates = FALSE et fausse l'evaluation).
spotify <- spotify[!duplicated(spotify$track_id), ]

# Separation directe des variables explicatives X et de la cible y (sans tirage au sort)
X <- spotify[, variables]
X
y <- factor(spotify$track_genre)
y
dim(X)
table(y)

# Exploration visuelle des variables par genre (boxplot vu en TP1)
# [HORS TP - RAISON] : png() et dev.off() sauvegardent la figure pour le poster/PPT.
png("figures/2_boxplots_variables.png", width = 1200, height = 800)
par(mfrow = c(3, 3))
for (v in variables) {
  boxplot(X[, v] ~ y, col = couleurs, main = v, xlab = "", ylab = v, outline = FALSE)
}
dev.off()

# Standardisation des variables : moyenne 0, ecart-type 1 (vu en TP4)
X_scaled <- scale(X)

# ==============================================================================
# ETAPE 3 : APPLICATION DES METHODES DE REDUCTION DE DIMENSIONNALITE (2D)
# ==============================================================================
# [HORS TP - RAISON] : Sys.time() et difftime() permettent de mesurer le temps
# de calcul de chaque methode (critere d'evaluation demande dans le sujet).

# --- Methode 1 : ACP (vue en TP3 avec FactoMineR) ---
t0 <- Sys.time()
res_pca <- PCA(X_scaled, scale.unit = TRUE, graph = FALSE)
res_pca$ind$coord
Y_pca <- as.data.frame(res_pca$ind$coord[, 1:2])
colnames(Y_pca) <- c("Dim1", "Dim2")
temps_pca <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

# Graphique des valeurs propres de l'ACP (vu en TP3)
png("figures/3a_acp_valeurs_propres.png", width = 700, height = 500)
print(fviz_eig(res_pca,ncp=9,addlabels = TRUE))
dev.off()

fviz_pca_var(res_pca)
#fviz_contrib(res_pca, choice = "var", axes = 1)
#fviz_contrib(res_pca, choice = "var", axes = 2)

# --- Methode 2 : Feature Selection (selection des 2 variables les plus discriminantes) ---
t0 <- Sys.time()
Y_fs <- as.data.frame(X_scaled[, c("energy", "danceability")])
colnames(Y_fs) <- c("Dim1", "Dim2")
temps_fs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

# --- Methode 3 : t-SNE (methode principale du projet) ---
set.seed(42)
t0 <- Sys.time()
res_tsne <- Rtsne(X_scaled, dims = 2, pca = FALSE, check_duplicates = FALSE)
Y_tsne <- as.data.frame(res_tsne$Y)
colnames(Y_tsne) <- c("Dim1", "Dim2")
temps_tsne <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

# Visualisation comparative des 3 projections en 2D (plot vu en TP2)
png("figures/3b_comparaison_projections.png", width = 1200, height = 450)
par(mfrow = c(1, 3))
plot(Y_pca$Dim1, Y_pca$Dim2, col = couleurs[y], pch = 16, cex = 0.7,
     main = "ACP (TP3)", xlab = "Dim 1", ylab = "Dim 2")
legend("topright", legend = levels(y), col = couleurs, pch = 16, cex = 1.8)

plot(Y_fs$Dim1, Y_fs$Dim2, col = couleurs[y], pch = 16, cex = 0.7,
     main = "Feature Selection", xlab = "Dim 1", ylab = "Dim 2")
legend("topright", legend = levels(y), col = couleurs, pch = 16, cex = 1.8)

plot(Y_tsne$Dim1, Y_tsne$Dim2, col = couleurs[y], pch = 16, cex = 0.7,
     main = "t-SNE (perplexite = 30)", xlab = "Dim 1", ylab = "Dim 2")
legend("topright", legend = levels(y), col = couleurs, pch = 16, cex = 1.8)

dev.off()


# ==============================================================================
# ETAPE 4 : EVALUATION PAR CLASSIFICATION SVM (METHODE DU TP4)
# ==============================================================================
# Pour evaluer objectivement quelle projection 2D conserve le mieux l'information
# des genres musicaux, on applique exactement la demarche du TP4 :
# entrainement d'un modele SVM (e1071) et calcul de l'Accuracy et du F1-score
# via confusionMatrix (caret), en comparant avec les 9 variables d'origine.

# Separation Train (80%) / Test (20%) identique pour toutes les methodes (TP4)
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

# Calcul des scores pour les donnees originales (9D) et les 3 projections (2D)
score_orig <- evaluer_svm(X_scaled, y, split)
score_pca  <- evaluer_svm(Y_pca, y, split)
score_fs <- evaluer_svm(Y_fs, y, split)
score_tsne <- evaluer_svm(Y_tsne, y, split)

# Affichage des resultats de comparaison
resultats_comparaison <- rbind(
  Original_9D = c(score_orig, Temps_sec = 0),
  ACP_2D      = c(score_pca,  Temps_sec = temps_pca),
  FS_2D       = c(score_fs, Temps_sec = temps_fs),
  tSNE_2D     = c(score_tsne, Temps_sec = temps_tsne)
)
print(round(resultats_comparaison, 3))


# ==============================================================================
# ETAPE 5 : EFFET DU PARAMETRE DE PERPLEXITE (AVANTAGES / INCONVENIENTS)
# ==============================================================================
# La perplexite regle la taille du voisinage local pris en compte par t-SNE.
perplexites <- c(5, 30, 100)
scores_perp <- data.frame()

png("figures/4_effet_perplexite.png", width = 1200, height = 450)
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
}
dev.off()

print(scores_perp)


# ==============================================================================
# ETAPE 6 : REPRODUCTIBILITE (TEST DE PLUSIEURS GRAINES ALEATOIRES)
# ==============================================================================
# t-SNE etant initialise aleatoirement, on verifie si les performances restent
# stables quand on change la graine aleatoire (set.seed).
graines <- c(1, 2, 3)
scores_repro <- data.frame()

png("figures/5_reproductibilite_graines.png", width = 1200, height = 450)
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
}
dev.off()

print(scores_repro)
print(mean(scores_repro$Accuracy))
print(sd(scores_repro$Accuracy))
# ==============================================================================
# ETAPE 7 : LIMITE DE t-SNE SUR UNE STRUCTURE COURBE (SWISS ROLL)
# ==============================================================================
swiss_roll <- read.csv("swiss_roll.csv", header = TRUE)
head(swiss_roll)
dim(swiss_roll)
str(swiss_roll)

X <- swiss_roll[, c("f0", "f1", "f2")]
X <- scale(X)


position_spirale <- swiss_roll[, 4]
y_sr <- cut(position_spirale, breaks = 6,
            labels = c("Bande 1", "Bande 2", "Bande 3", "Bande 4", "Bande 5", "Bande 6"))

# --- t-SNE ---
set.seed(42)
t0 <- Sys.time()
res_tsne <- Rtsne(X, dims = 2, perplexity = 15,  pca = FALSE, check_duplicates = FALSE)
Y_tsne <- as.data.frame(res_tsne$Y)
colnames(Y_tsne) <- c("Dim1", "Dim2")
temps_tsne <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

couleurs <- c("blue", "orange", "forestgreen", "red", "purple", "darkturquoise")

# Visualisation comparative des 3 projections en 2D (plot vu en TP2)
png("figures/7b_swiss_roll_tSNE.png", width = 1200, height = 450)
par(mfrow = c(1, 1))
plot(Y_tsne$Dim1, Y_tsne$Dim2, col = couleurs[y_sr], pch = 16, cex = 1.8,
     main = "t-SNE", xlab = "Dim 1", ylab = "Dim 2")

dev.off()

