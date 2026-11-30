# Recherche: vererbte Merkmale, die über Wechselwirkung wirken

Stand: 30. November 2026. Geprüft heißt: Titel, Autoren und Kernaussage am Abstract oder an der
genannten Stelle gelesen. Schlussfolgerungen für die Brutmaschine stehen getrennt unter
„Folgerungen“ und sind Hypothesen, keine Befunde.

## Frage

Welche Konzepte beschreibt die Forschung für ein verborgenes, vererbtes Merkmal eines Individuums,
das sich erst in der Wechselwirkung mit anderen zeigt? Was sagt sie über die Wirkung solcher
Wechselwirkungen auf die Leistung einer Gruppe?

## Ausgangslage im Repository

- Die Seele aus Schritt 2 ist ein vererbter Phasenvektor. Eine Beobachtung zieht die Phasen zweier
  Worker zueinander; κ ist nach dem Kuramoto-Modell benannt (`.scratch/universum-erfinden/spec.md`,
  Q60). Das ist eine angleichende Kopplung.
- Der Pilot fand keinen Effekt auf die Lösezeit. Die Phasen entscheiden nur zwischen gleich gebauten
  Antworten und können deshalb nicht früh wirken (`docs/pilot-step2/README.md`). Die Worker einer
  Stufe zeigen schon durch Vererbung fast gleich, auch bei κ = 0 (Kohärenz 0,886).

## Befunde

### 1. Angleichende Wechselwirkung senkt die Vielfalt

- Lorenz, Rauhut, Schweitzer und Helbing 2011 (PNAS 108(22):9020–9025,
  doi:10.1073/pnas.1008636108): In einem Versuch mit 144 Personen verringerte schon milder sozialer
  Einfluss die Vielfalt der Schätzungen, ohne den kollektiven Fehler zu senken. [geprüft, Abstract]
- Liang et al. 2024 (EMNLP, arXiv:2305.19118): Selbstreflexion eines Sprachmodells leidet unter
  „Degeneration-of-Thought“. Hat das Modell Vertrauen in eine Lösung gefasst, erzeugt es keine neuen
  Gedanken mehr. Eine Debatte mehrerer Agenten mit Gegenpositionen soll das aufbrechen. [geprüft, Abstract]
- Hegazy 2024 (arXiv:2410.12853): In Debatten nach Du et al. stärkt Vielfalt der Modelle und
  Strategien das Schlussfolgern. [geprüft, Abstract; Preprint]

### 2. Wechselwirkende Phänotypen: das Merkmal hängt an den Genen der Partner

- Moore, Brodie und Wolf 1997 (Evolution 51(5):1352–1362, doi:10.1111/j.1558-5646.1997.tb01458.x):
  „Interacting phenotypes“ sind Merkmale, deren Ausprägung durch die Wechselwirkung mit Artgenossen
  bestimmt wird. Ist das wirkende Merkmal des Partners erblich, entsteht ein indirekter genetischer
  Effekt. Die Evolution kann dadurch stark beschleunigt oder gebremst werden. Sie findet sogar statt,
  wenn die direkten genetischen Effekte keine Varianz haben. [geprüft, Abstract]
- De Lisle, Bolnick, Brodie, Moore und McGlothlin 2022 (Evolution 76(3):429–444,
  doi:10.1111/evo.14427) übertragen das auf Wechselwirkungen zwischen Arten. [geprüft, Abstract]

### 3. Persönlichkeit durch soziale Nischen: Wechselwirkung treibt auseinander

- Bergmüller und Taborsky 2010 (Trends Ecol. Evol. 25(9):504–511,
  doi:10.1016/j.tree.2010.06.012): Soziale Konflikte und alternative soziale Optionen können
  Unterschiede im Verhalten begünstigen, die über die Zeit beständig sind. Auslöser ist der Nutzen
  verminderter Konflikte zwischen Partnern. [geprüft, Abstract]
- Montiglio, Ferrari und Réale 2013 (Phil. Trans. R. Soc. B 368:20120343,
  doi:10.1098/rstb.2012.0343) nennen als Mechanismen frequenzabhängige und zustandsabhängige Selektion
  sowie soziale Wahrnehmung und geben ein Modell, wie man Nischenbildung misst. [geprüft, Abstract]
- Wolf, van Doorn, Leimar und Weissing 2007 (Nature 447:581–584, doi:10.1038/nature05835): Ein
  Evolutionsmodell erklärt beständige Persönlichkeiten adaptiv aus dem Zielkonflikt zwischen jetziger
  und künftiger Fortpflanzung. [geprüft, Abstract]
- Gegenbefund: Carter, English und Clutton-Brock 2014 (J. Evol. Biol. 27(5):815–825,
  doi:10.1111/jeb.12358) fanden bei weiblichen Erdmännchen keine Stütze für soziale
  Nischenbildung als Ursache kooperativer Persönlichkeit. [geprüft, Abstract]

### 4. Arbeitsteilung durch Reaktionsschwellen

- Theraulaz, Bonabeau und Deneubourg 1998 (Proc. R. Soc. B 265:327–332,
  doi:10.1098/rspb.1998.0299): Jedes Individuum hat je Aufgabe eine Reaktionsschwelle. Eine Aufgabe
  auszuführen senkt die Schwelle, sie nicht auszuführen hebt sie. Aus anfangs gleichen Individuen
  entstehen so Spezialisten. [geprüft, Abstract in PMC1688885]

### 5. Reaktionsnorm: Merkmal mal Umwelt

- Via und Lande 1985 (Evolution 39(3):505–522, doi:10.1111/j.1558-5646.1985.tb00391.x): Die
  Reaktionsnorm beschreibt die mittlere Ausprägung eines Genotyps in verschiedenen Umwelten. Die
  Wechselwirkung von Genotyp und Umwelt hängt mit der genetischen Korrelation über die Umwelten
  zusammen. [geprüft, Abstract]

### 6. Entsprechungen im maschinellen Lernen

- Negative Correlation Learning (Liu und Yao 1999, Neural Networks 12(10):1399–1404): Alle Netze
  eines Ensembles lernen gleichzeitig und über einen Korrelations-Strafterm wechselwirkend. Das
  erzeugt negativ korrelierte Netze, die sich spezialisieren und zusammenarbeiten. [geprüft am
  Abstract auf scholars.ln.edu.hk; Volltext nicht gelesen]
- Reeve und Brown (arXiv:1803.00314, Abschn. 2.2): Der zweite Term der NCL-Regel schiebt die Ausgabe
  eines Members vom Ensemble-Mittel weg. [geprüft]
- Gegenbefund: Yunis 2026 (arXiv:2608.28948, Abschn. 5.4.1, Dissertation „From the Loss Landscape
  to Diverse Feature Learning in Neural Networks“) fand für NCL-Ensembles keinen signifikanten
  Unterschied zu zufälligen Ensembles bei Daten außerhalb der Trainingsverteilung. [geprüft, Tab. 5.5]
- Fitness Sharing (Goldberg und Richardson 1987, ICGA): Die Fitness eines Individuums wird durch die
  Zahl ähnlicher Individuen geteilt. Das erhält die Vielfalt der Population. [geprüft an
  Sekundärquellen, Sareni und Krähenbühl 1998, IEEE TEVC 2(3), doi:10.1109/4235.735432]
- ROMA (Wang, Dong, Lesser und Zhang, ICML 2020, arXiv:2003.08039): Rollen entstehen im
  Multi-Agenten-Lernen von selbst. Agenten mit ähnlicher Rolle teilen ihr Lernen und spezialisieren
  sich auf Teilaufgaben. [geprüft, Abstract]

## Folgerungen für die Brutmaschine (Hypothesen)

1. Die jetzige Seele koppelt angleichend. Nach Lorenz et al. 2011 ist von einer solchen Kopplung kein
   Gewinn für die Gruppe zu erwarten. Das passt zum Nullbefund des Piloten. Die Hauptursache dort ist
   aber eine andere: Die Phasen wirken nur bei Gleichstand.
2. Ein Merkmal mit mehr Gehalt wäre eine vererbte Reaktionsnorm. Sie bestimmt, wie ein Worker auf die
   Merkmale einer Aufgabe antwortet, und wirkt damit in jedem Schritt.
3. Die Wechselwirkung sollte nach den Befunden 2 bis 4 und 6 Unterschiede belohnen: indirekte Effekte
   der Partner, Schwellen, die sich durch Ausführen senken, oder ein Strafterm für Ähnlichkeit wie bei
   NCL und Fitness Sharing.
4. Ein Versuch dazu bräuchte drei Arme: ohne Wechselwirkung, mit angleichender Kopplung (der jetzige
   Schritt 2) und mit differenzierender Wechselwirkung. Gemessen werden Lösezeit und Vielfalt der
   Antworten. Die Vorhersage aus der Literatur ist, dass nur der dritte Arm die Vielfalt erhält.
   Carter et al. 2014 und Yunis 2026 (arXiv:2608.28948) zeigen, dass das nicht garantiert ist.

## Offen

- Liu und Yao 1999 und Goldberg und Richardson 1987 im Volltext lesen.
- Prüfen, ob es Arbeiten gibt, die indirekte genetische Effekte in evolutionären Algorithmen
  umsetzen.
- Bonabeau, Theraulaz und Deneubourg 1996 (fester Schwellenwert) steht in `spec.md` und ist hier
  nicht erneut geprüft.
