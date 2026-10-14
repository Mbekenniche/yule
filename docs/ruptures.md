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
