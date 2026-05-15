# RDHEI — Reversible Data Hiding in Encrypted Images

> **BPP + AGP + Huffman Adaptatif + Chiffrement Chaotique Total (8 bits)**  
> Méthode originale combinant les travaux de Wu et al. (2019) et Qin et al. (2022)

---

## Présentation

Ce projet implémente une méthode de **dissimulation réversible de données dans des images chiffrées** (RDHEI). L'objectif est de permettre l'insertion d'un message secret dans une image déjà chiffrée, tout en garantissant :

- la **reconstruction parfaite** de l'image originale (PSNR = ∞)
- un **chiffrement total** de tous les 8 bits de chaque pixel (entropie ≈ 8,0 bits/px)
- un **taux d'embarquement (ER) supérieur** aux méthodes de référence

### Comparaison des taux d'embarquement

| Méthode | ER (bpp) |
|---|---|
| Wu et al. (2019) — IEEE Access | ~2,275 |
| Qin et al. (2022) — CMC | ~3,860 |
| **Méthode proposée** | **≥ 4,0** (image corrélée, l=1) |

---

## Architecture de la méthode

```
Image originale
      │
      ▼
 ┌─────────┐    ┌─────────────────────────────────────────────┐
 │   BPP   │    │  Pixel EMBARQUABLE (type 1) :               │
 │ [Wu19]  │    │  [ k bits code(E) ][ 8-k bits AGP libres ]  │
 └────┬────┘    │                                             │
      │         │  Pixel REF / NON-EMBARQUABLE (type 0/2) :   │
      ▼         │  [ mu bits valeur I2 ][ l bits I1 chiffré ] │
 ┌─────────┐    └─────────────────────────────────────────────┘
 │   AGP   │
 │ [Qin22] │    I1 est chiffré IN-SITU dans les l LSB
 └────┬────┘    des pixels ref/non-emb → coût auxiliaire = 0
      │
      ▼
 ┌──────────┐
 │ Huffman  │    Chiffrement XOR Logistic Map sur 8 bits/pixel
 │ adaptatif│    → entropie chiffrée ≈ 8,0 bits/px
 └──────────┘
```

### Trois composantes principales

**BPP — Bit Plane Partition** `[Wu19 Eq.(1)]`  
Sépare chaque pixel en `I1` (les `l` LSB) et `I2` (les `8-l` MSB). La prédiction AGP s'applique sur `I2` uniquement.

**AGP — Adaptive Gradient Prediction** `[Qin22 Eq.(1)-(4)]`  
Prédit `I2(i,j)` à partir des pixels voisins en détectant la direction des gradients (horizontal, vertical, diagonal, anti-diagonal). L'erreur de prédiction `E = I2 - pred` est très concentrée autour de zéro sur les images naturelles.

**Huffman adaptatif** `[Qin22 Sec. 2.1.2]`  
Encode les erreurs fréquentes (`freq ≥ 1/256`) sur `k ≤ 8` bits. Les `8 - k` bits restants constituent l'espace AGP libre utilisé pour insérer les données secrètes.

---

## Structure du projet

```
projet_rdhei_v3.py      # Script principal
requirements.txt        # Dépendances Python
README.md               # Ce fichier

rdhei_outputs/          # Généré automatiquement à l'exécution
├── 1_originale.png
├── 2_pretraitee.png
├── 3_chiffree.png
├── 4_chiffree_marquee.png
├── 5_recuperee.png
├── meta.pkl
├── rdhei_resultats.png
└── securite_analyse.png
```

---

## Installation

### Prérequis

- Python 3.9 ou supérieur
- pip

### Étapes

```bash
# Cloner ou copier le projet
cd mon_projet_rdhei

# Créer un environnement virtuel (recommandé)
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows

# Installer les dépendances
pip install -r requirements.txt
```

---

## Utilisation

```bash
python projet_rdhei_v3.py
```

Le script est interactif et guide l'utilisateur à travers deux phases.

### Phase 1 — Encodage

```
Chemin de l'image (niveaux de gris) : lena.png
l (1 ou 2) [défaut=1] : 1
Message à cacher : Message confidentiel
```

| Paramètre | Description |
|---|---|
| Chemin image | Image PNG/BMP/JPEG en niveaux de gris. Si le fichier est introuvable, une image de test 256×256 est générée automatiquement. |
| `l` | Nombre de bits LSB extraits par BPP. `l=1` maximise l'ER (~4-5 bpp). `l=2` réduit légèrement l'ER (~3-4 bpp) mais améliore la prédiction sur certaines images. |
| Message | Texte UTF-8 à dissimuler. Tronqué automatiquement si la capacité est dépassée. |

### Phase 2 — Décodage

```
Choix (1/2/3) :
  1 — Message uniquement  (clé d'extraction)
  2 — Image uniquement    (clé image = seed chaotique)
  3 — Tout récupérer
```

---

## Sorties générées

| Fichier | Description |
|---|---|
| `1_originale.png` | Image d'entrée |
| `2_pretraitee.png` | Après BPP + AGP + Huffman |
| `3_chiffree.png` | Après chiffrement total XOR |
| `4_chiffree_marquee.png` | Avec données secrètes insérées |
| `5_recuperee.png` | Image reconstruite (PSNR = ∞) |
| `meta.pkl` | Métadonnées nécessaires au décodage (clés, tables) |
| `rdhei_resultats.png` | Figure comparative (images + graphe ER) |
| `securite_analyse.png` | Figure d'analyse cryptographique complète |

---

## Métriques de sécurité calculées

Le script calcule automatiquement les indicateurs cryptographiques suivants après chiffrement.

| Métrique | Description | Valeur idéale |
|---|---|---|
| Entropie de Shannon | Uniformité de la distribution des pixels chiffrés | 8,0 bits/px |
| Corrélation H/V/D | Corrélation entre pixels adjacents (horizontal, vertical, diagonal) | ≈ 0 |
| NPCR | Taux de changement de pixels pour une variation d'un bit de la clé | 99,6094 % |
| UACI | Intensité moyenne de changement pour une variation d'un bit de la clé | 33,4635 % |
| Espace de clé | Nombre de clés possibles (graine IEEE 754 double 64 bits) | 2⁶⁴ ≈ 1,8 × 10¹⁹ |

---

## Détail technique — Chiffrement total sans perte d'ER

Le chiffrement total (8 bits par pixel) est obtenu sans surcoût en informations auxiliaires grâce au placement in-situ de `I1`.

**Problème :** si `I1` est stocké dans les aux, cela coûte `l × M × N` bits. Pour `l=2`, image 512×512 → 524 288 bits perdus ≈ 2 bpp de perte d'ER.

**Solution retenue :** `I1` est placé dans les `l` LSB des pixels référence et non-embarquables (qui possèdent toujours `l` bits disponibles après leurs `mu` bits de valeur `I2`). L'ensemble des 8 bits est ensuite chiffré par XOR chaotique. À la reconstruction, le récepteur disposant de la clé image `K_s` déchiffre les 8 bits et lit `I1` directement depuis les `l` LSB de ces pixels.

```
Pixel ref/non-emb (avant chiffrement) :
  [ mu bits I2 | l bits I1 ]  ← 8 bits, tous chiffrés ensuite

Pixel embarquable (avant chiffrement) :
  [ k bits code(E) | (8-k) bits 0 ]  ← 8 bits, tous chiffrés ensuite
```

Coût auxiliaire résultant : table Huffman + seed = < 500 bits ≈ **0 bpp**.

---

## Références

```bibtex
@article{wu2019rdhei,
  author  = {Wu, Hao-Tian and Cheung, Yiu-Ming and Yang, Zhenyu and Tang, Shaohua},
  title   = {A High-Capacity Reversible Data Hiding Scheme for Encrypted Images Employing
             Vector Quantization Prediction},
  journal = {IEEE Access},
  year    = {2019},
  volume  = {7},
  pages   = {91288--91298}
}

@article{qin2022rdhei,
  author  = {Qin, Chuan and He, Zhaohong and Yao, Heng and Cao, Feilong and Gao, Lin},
  title   = {Reversible Data Hiding in Encrypted Image with Separable Capability and
             High Embedding Capacity},
  journal = {Computers, Materials \& Continua (CMC)},
  year    = {2022},
  volume  = {71},
  number  = {2},
  pages   = {3897--3916}
}
```

---

## Remarques

- Le script fonctionne uniquement sur des **images en niveaux de gris**. Les images couleur sont automatiquement converties en niveaux de gris à l'ouverture.
- Le fichier `meta.pkl` contient toutes les informations nécessaires au décodage (tables Huffman, clés, cartes de pixels). Il doit être conservé avec `4_chiffree_marquee.png` pour permettre la reconstruction.
- La reconstruction parfaite (`PSNR = ∞`) est garantie uniquement si `meta.pkl` n'a pas été altéré.
- Sur les images très texturées (haute fréquence spatiale), l'ER peut être inférieur à 3,860 bpp car les erreurs AGP sont moins concentrées et les codes Huffman sont plus longs.

---

## Licence

Projet académique — à des fins de recherche et d'enseignement.
