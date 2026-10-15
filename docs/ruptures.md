# Détection de ruptures par la divergence de Kullback-Leibler

`uv run python -m yule.kl_divergence` recalcule tout ce qui suit, sur les rendements
logarithmiques des quatre actions.

## Méthode

On ajuste une gaussienne avant et après une date candidate m, et on mesure leur écart par la
divergence de Kullback-Leibler symétrique :

D = (σ₁² + Δμ²) / (2σ₂²) + (σ₂² + Δμ²) / (2σ₁²) − 1

Les rendements ont une moyenne proche de zéro : D réagit surtout aux changements de variance.
Les ruptures trouvées sont des **changements de régime de volatilité**.

- **Analyse globale** : D(m) entre `[1, m]` et `[m+1, T]`, avec m* = argmax D(m). Sans marge, le
  maximum tombe toujours sur un bord (la variance d'un petit bloc est bruitée, ce qui fait
  exploser D). On calcule donc D(m) pour m entre 10 % et 90 % de T.
- **Analyse locale** : fenêtres de r jours de chaque côté de m, pour r + 1 ≤ m ≤ T − r.
- **Plusieurs ruptures** : l'argmax ne donne qu'une date. On garde tous les pics de la courbe
  locale au-dessus d'un seuil, séparés d'au moins r jours (les fenêtres de deux pics plus
  proches se recouvrent : c'est la même rupture).
- **Seuil** : le logarithme du rapport des variances a un écart-type d'environ 2/√r. Un pic est
  retenu si le rapport des variances s'écarte de 1 d'au moins 6 écarts-types, soit
  D ≥ cosh(12/√r) − 1 (3,5 pour r = 30, 1,5 pour r = 60, 0,66 pour r = 120). Un seuil en
  médiane + MAD a été essayé d'abord : la courbe est asymétrique et très autocorrélée, et ce
  seuil gardait des pics dans un simple bruit blanc. À 6 écarts-types, le bruit blanc reste
  propre ; à 5, les actions donnent 3 à 8 pics par fenêtre, à 7, il ne reste presque que Covid.

## Résultats

Fenêtres r = 30, 60 et 120 jours. « Stable » : retrouvée avec les trois fenêtres, à moins de
45 jours d'écart.

| Action | argmax global | Ruptures stables | Covid (févr.-mars 2020) | Rachat de Credit Suisse (19/03/2023) |
|---|---|---|---|---|
| Nestlé | 2025-09-29 | déc. 2019 - févr. 2020 | r = 30 : dans la période ; r = 60 : 8 j avant ; r = 120 : 44 j avant | aucune rupture à moins d'un an |
| UBS | 2020-02-20 | 17-19 févr. 2020 | dans la période pour les trois r | 17 j avant (r = 30 et 60), 423 j avant (r = 120) |
| Novartis | 2025-04-03 | janv. - févr. 2020 | r = 30 et 120 : dans la période ; r = 60 : 8 j avant | aucune rupture à moins de 2 ans |
| Zurich Insurance | 2018-01-29 | janv. - févr. 2020 ; avr. - mai 2025 | r = 30 et 120 : dans la période ; r = 60 : 18 j avant | aucune rupture à moins de 2 ans |

Ce que l'on lit :

- **Covid** : les quatre actions ont une rupture dans la fenêtre ou quelques semaines avant,
  pour les trois valeurs de r. C'est la seule rupture stable de Nestlé, Novartis et UBS. Les
  ruptures de juin-août 2020 (retour au calme) apparaissent aussi, avec deux ou trois r.
- **Credit Suisse** : seule UBS réagit, avec un pic le 2 mars 2023 pour r = 30 et 60. Il
  précède de 17 jours la date du rachat : le pic marque le passage au régime agité de mars
  2023, pas le jour du rachat lui-même (la crise bancaire commence avant l'annonce). Avec
  r = 120, aucun pic ne reste en mars 2023. Les trois autres actions, suisses mais pas bancaires, ne bougent pas.
- **Sensibilité à r** : r = 30 donne 1 à 5 ruptures, r = 120 en donne 2 à 5, mais ce ne sont pas
  les mêmes à part Covid. Une fenêtre large lisse les épisodes courts et décale les pics de
  plusieurs semaines. Au-delà de Covid, les ruptures sont à prendre avec prudence : elles ne
  sont pas stables d'une fenêtre à l'autre.
- **Argmax global** : il dépend de l'action et ne désigne pas toujours une crise (Nestlé et
  Novartis : fin de série, un régime calme face au reste de la période ; UBS : Covid). Les
  ruptures multiples de l'analyse locale sont plus informatives.

## Vraisemblance gaussienne

`uv run python -m yule.log_likelihood` recalcule ce qui suit.

Un segment de n points est modélisé par une gaussienne dont la moyenne et la variance sont les
estimateurs du maximum de vraisemblance (covariance en 1/N). Sa log-vraisemblance vaut
L = −n/2 · (ln(2π σ²) + 1).

- **Analyse globale** : L[m] = L[1, m] + L[m+1, T], avec m* = argmax. Comme pour la divergence
  KL, la vraisemblance d'un petit bloc n'est pas bornée quand sa variance tend vers 0 : on garde
  la même marge de 10 % de T.
- **Analyse locale** : p points de chaque côté de m. La vraisemblance brute d'une fenêtre dépend
  du niveau de volatilité qu'elle contient, on ne peut pas la comparer d'un m à l'autre. On
  trace donc le **gain** apporté par une rupture en m : la vraisemblance des deux moitiés moins
  celle de la fenêtre entière de 2p points supposée sans rupture. Ce gain est toujours positif.
- **Seuil** : même critère que pour KL, un rapport des variances à 6 écarts-types de 1. Le gain
  vaut alors p · ln cosh(6/√p) (environ 18 quand p est grand). Même espacement minimal (p jours)
  et mêmes fenêtres (30, 60, 120).

### Comparaison avec la divergence KL

Les dates des deux détecteurs sont **identiques** pour les quatre actions et les trois
fenêtres : 7 dates pour Nestlé, UBS 12, Novartis 4 et Zurich 12, sans aucune date trouvée par
un seul des deux. Ce n'est pas un hasard. Avec des moyennes presque égales, KL et le gain de
vraisemblance sont deux fonctions croissantes du seul rapport des variances des deux fenêtres ;
leurs courbes locales ont une corrélation de rang de 0,9999 à 1. Sur des rendements, le choix
entre les deux ne change donc rien pour l'analyse locale.

| Action | argmax global, vraisemblance | argmax global, KL | Ruptures locales (identiques pour KL et vraisemblance) |
|---|---|---|---|
| Nestlé | 2020-02-11 | 2025-09-29 | r = 30 : 2020-02-10 ; r = 60 : 2020-01-24, 2020-05-25, 2025-01-24 ; r = 120 : 2019-12-19, 2020-08-03, 2021-11-26 |
| UBS | 2020-02-20 | 2020-02-20 | r = 30 : 2020-02-19, 2023-03-02 ; r = 60 : 2020-02-19, 2020-06-11, 2023-03-02, 2023-06-05, 2025-06-19 ; r = 120 : 2018-02-02, 2020-02-17, 2020-08-11, 2022-01-20, 2025-06-18 |
| Novartis | 2025-02-24 | 2025-04-03 | r = 30 : 2020-02-19 ; r = 60 : 2020-01-24 ; r = 120 : 2020-02-19, 2020-08-12 |
| Zurich Insurance | 2020-01-23 | 2018-01-29 | r = 30 : 2019-01-23, 2020-02-19, 2020-06-11, 2025-03-03, 2025-05-16 ; r = 60 : 2018-10-05, 2020-01-14, 2020-06-05, 2025-05-08 ; r = 120 : 2020-02-11, 2020-08-13, 2025-04-22 |

Les deux détecteurs ne se séparent que sur l'**analyse globale**. La vraisemblance pèse chaque
bloc par sa taille (n · ln σ²), la divergence KL non : elle compare seulement les deux lois.
Le résultat est que l'argmax de vraisemblance tombe sur le début de 2020 (Covid) pour Nestlé, UBS et Zurich, alors
que celui de KL donne pour Nestlé et Novartis un bloc calme de fin de série. Comme pour KL, un
seul argmax ne suffit pas : les ruptures locales sont plus informatives.

## Détection multivariée sur la covariance jointe

`uv run python -m yule.multivariate` recalcule ce qui suit.

Les quatre rendements forment un vecteur de dimension K = 4. Sur chaque côté de m, on ajuste une
gaussienne à K dimensions (moyenne et covariance du maximum de vraisemblance). Une rupture peut
alors être un changement de volatilité **ou de corrélation**. Les deux détecteurs sont les mêmes
que pour une action, avec les formules à K dimensions : divergence KL symétrique
D = ½ [tr(Σ₂⁻¹Σ₁) + tr(Σ₁⁻¹Σ₂) + Δμᵀ(Σ₁⁻¹ + Σ₂⁻¹)Δμ − 2K], et log-vraisemblance
L = −n/2 · (K ln 2π + ln det Σ + K). Pour K = 1, le code multivarié redonne le code univarié
(testé).

Garde-fous sur les covariances :

- **r > K** exigé pour les fenêtres locales et pour les blocs de l'analyse globale (sinon la
  matrice est singulière) ; une `ValueError` est levée sinon ;
- matrices **symétrisées** (Σ + Σᵀ)/2 après le calcul par sommes cumulées ;
- **régularisation** Σ + εI avec ε = 10⁻⁶. Les rendements sont **standardisés** avant (moyenne 0,
  variance 1), donc ε est négligeable devant les variances ; il ne joue que si une fenêtre donne
  une matrice presque singulière (deux actions qui bougent comme une seule) ;
- **seuil** : celui de la version univariée, multiplié par le rapport des quantiles du χ² à
  K(K+3)/2 et à 2 degrés de liberté (nombre de paramètres d'un changement de moyenne et de
  covariance), pour garder la même probabilité de fausse alarme. Il vaut le seuil univarié pour
  K = 1.

**Fusion** : les dates trouvées action par action (divergence KL locale, mêmes fenêtres) sont
regroupées quand elles sont à moins de 45 jours les unes des autres. Chaque groupe est résumé
par sa date moyenne et sa dispersion (écart-type, en jours), comme dans la partie 2 du TP.
Appliquée aux argmax globaux des quatre actions, la fusion donne le 2021-05-13 avec ±798 jours :
les actions n'ont pas le même argmax, cette moyenne ne veut rien dire.

### Covid 2020 et Credit Suisse 2023

Écart en jours entre la rupture la plus proche et l'événement (Covid : février-mars 2020 ;
Credit Suisse : 19 mars 2023). Négatif : la rupture précède l'événement. « - » : aucune rupture
à moins de 90 jours. Fusion : écart de la date moyenne (± dispersion, nombre d'actions).

| r | Événement | Joint vraisemblance | Joint KL | Fusion | Nestlé | UBS | Novartis | Zurich |
|---|---|---|---|---|---|---|---|---|
| 30 | Covid | 0 | 0 | 0 (±4, 4/4) | 0 | 0 | 0 | 0 |
| 30 | Credit Suisse | −10 | −10 | −17 (±0, 1/4) | - | −17 | - | - |
| 60 | Covid | 0 | −18 | −4 (±13, 4/4) | −8 | 0 | −8 | −18 |
| 60 | Credit Suisse | −23 | −59 | −17 (±0, 1/4) | - | −17 | - | - |
| 120 | Covid | 0 | 0 | 0 (±3, 3/4) | −44 | 0 | 0 | 0 |
| 120 | Credit Suisse | +73 | +73 | - | - | - | - | - |

- **Covid** : les trois approches trouvent la rupture. La détection jointe la donne en une seule
  date pour les quatre actions (12 février 2020 pour r = 30 et 120). La fusion y arrive aussi
  quand les quatre actions en ont une, avec une dispersion de 3 à 13 jours.
- **Credit Suisse** : c'est là que la détection jointe se distingue. Elle trouve une rupture à
  10 jours (r = 30) puis 23 jours (r = 60) avant la date, le 9 mars 2023 pour r = 30, alors
  qu'une seule action (UBS) a une rupture individuelle. La fusion ne fait que reprendre celle
  d'UBS (1 action sur 4, dispersion nulle, donc non confirmée par les autres). Le vecteur
  conjoint voit donc quelque chose que les actions prises séparément ne voient pas : c'est ce
  qu'on attend d'un changement de corrélations (stress bancaire qui se propage à l'ensemble du
  marché suisse). Je n'ai pas isolé ce mécanisme, on ne peut dire que le résultat est cohérent
  avec cette lecture. Avec r = 120, la rupture jointe est à +73 jours, trop loin pour être
  attribuée à l'événement.
- **KL et vraisemblance** ne sont plus équivalentes : avec plusieurs variables, elles ne sont
  plus des fonctions croissantes d'un seul nombre. Leurs ruptures coïncident pour r = 120, 7
  dates sur 9 pour r = 30 (la vraisemblance en ajoute deux), et diffèrent davantage pour r = 60.
