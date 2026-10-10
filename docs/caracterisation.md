# Caractérisation du risque

Les figures se regénèrent avec `uv run python -m yule.figures`, dans le dossier `figures/`.
Période : octobre 2016 à septembre 2026, soit 2 510 jours de bourse. Avec autant de jours,
une autocorrélation est significative au-delà de ±0,039.

## Les rendements n'ont presque pas de mémoire

Pour les quatre actions, l'ACF des rendements reste presque entièrement dans la bande de
confiance, et la densité spectrale est plate. Quelques retards isolés en sortent : 2 à 4 sur 40
pour Nestlé, UBS et Novartis, à peu près ce que le hasard produit seul (5 % des retards) ; 8 pour
Zurich Insurance, mais
toujours sous 0,10. Les rendements se comportent presque comme un bruit blanc : leur passé ne
permet pas de les prévoir.

## La volatilité a une mémoire longue

L'ACF de la volatilité est positive et au-dessus de la bande sur les 40 retards tracés, et elle
ne décroît que lentement. Les journées agitées arrivent par périodes. La densité spectrale le
confirme : 11 à 22 fois plus de puissance dans les basses fréquences que dans les hautes.

| Action | ACF à 1 jour | à 5 jours | à 20 jours | PACF significative jusqu'à |
|---|---|---|---|---|
| Nestlé | 0,44 | 0,32 | 0,17 | 6 jours |
| UBS | 0,50 | 0,34 | 0,13 | 5 jours |
| Novartis | 0,45 | 0,31 | 0,13 | 6 jours |
| Zurich Insurance | 0,62 | 0,49 | 0,24 | 5 jours |

Zurich Insurance a la volatilité la plus persistante. Au-delà de 5 ou 6 jours, la PACF ne sort
plus de la bande qu'à des retards isolés : un modèle AR d'ordre 5 environ devrait suffire, à
confirmer dans le ticket #6.

## Les épisodes visibles dans le spectrogramme

Le spectrogramme de la volatilité fait ressortir quelques périodes. Ses fenêtres font environ
trois mois, donc ces dates sont approximatives ; la détection de ruptures les datera
précisément.

- **Mars 2020, Covid** : l'épisode le plus fort pour les quatre actions.
- **Début 2022** : un épisode modéré pour Nestlé, UBS et Zurich Insurance, au moment de
  l'invasion de l'Ukraine.
- **Début 2023, Credit Suisse** : très net pour UBS, presque aussi fort que le Covid ; faible
  pour Zurich Insurance, à peine visible pour Nestlé et Novartis.
- **Printemps 2025** : un épisode pour les quatre actions, le plus marqué chez UBS,
  probablement le choc des droits de douane américains d'avril 2025.

## En bref

La volatilité, et non le rendement, porte l'information exploitable : elle est persistante,
donc prévisible, et elle change de régime lors des crises. C'est elle que les tickets suivants
modélisent et surveillent.
