# Recherche: Neuromodulation, Interozeption und Bewusstseinstheorien

Stand: 30. November 2026. Geprüft heißt: Titel, Autoren und Kernaussage am Abstract gelesen.
Folgerungen für die Brutmaschine stehen getrennt; sie sind aus den Befunden abgeleitet und stehen so
in keiner Quelle.

## Frage

1. Wie verändern Neuromodulatoren wie Dopamin, Serotonin, Noradrenalin und Acetylcholin die
   Verarbeitung und das Lernen in neuronalen Schaltkreisen?
2. Wie entstehen Gefühle nach den heutigen Modellen der Interozeption?
3. Wie gut sind die Theorien des Bewusstseins empirisch gestützt?
4. Welche Arbeiten übertragen Neuromodulation in künstliche Netze?

## Befunde

### 1. Die Zwischenebene heißt Neuromodulation

- Marder 2012 (Neuron 76(1):1–11, doi:10.1016/j.neuron.2012.09.010): Neuromodulatoren ändern die
  Feuereigenschaften von Neuronen und die wirksame Stärke von Synapsen. Sie konfigurieren Schaltkreise
  um und ändern deren Ausgabe oft stark. Das anatomische Konnektom gibt nur eine Minimalstruktur vor;
  die neuromodulatorische Umgebung legt die funktionalen Schaltkreise fest. [geprüft, Abstract]
- Doya 2002 (Neural Networks 15(4–6):495–506, doi:10.1016/s0893-6080(02)00044-8): Die aufsteigenden
  Neuromodulatorsysteme liefern globale Signale, die verteiltes Lernen steuern. Dopamin meldet den
  Fehler der Belohnungsvorhersage, Serotonin steuert deren Zeitskala, Noradrenalin den Zufall in der
  Handlungswahl und Acetylcholin die Geschwindigkeit, mit der Gedächtnis aktualisiert wird.
  [geprüft, Abstract]
- Mei, Muller und Ramaswamy 2022 (Trends Neurosci. 45(3):237–250, doi:10.1016/j.tins.2021.12.008)
  ordnen Neuromodulatorsysteme Prinzipien tiefer Netze zu und skizzieren, wie man sie in tiefe Netze
  überträgt. [geprüft, Abstract]

### 2. Gefühl als Modell des eigenen Körperzustands

- Seth 2013 (Trends Cogn. Sci. 17(11):565–573, doi:10.1016/j.tics.2013.09.007): „Interoceptive
  inference“ fasst subjektive Gefühlszustände als Ergebnis aktiv erschlossener, vorhersagender
  Modelle der Ursachen innerer Körpersignale. [geprüft, Abstract]
- Barrett 2017 (Soc. Cogn. Affect. Neurosci. 12(1):1–23, doi:10.1093/scan/nsw154): Die Theorie der
  konstruierten Emotion ist ein rechnerischer Ansatz über aktive Inferenz, Interozeption und
  Kategorisierung. [geprüft, Abstract]

### 3. Bewusstsein: keine bestätigte Theorie

- Cogitate Consortium et al. 2025 (Nature 642:133–142, doi:10.1038/s41586-025-08888-1): Ein
  präregistrierter Vergleich von Integrated Information Theory und Global Neuronal Workspace Theory
  mit 256 Personen stützt einzelne Vorhersagen beider Theorien, stellt aber zentrale Annahmen beider
  in Frage. [geprüft, Abstract]
- Butlin, Long, Elmoznino, Bengio, Birch et al. 2023 (arXiv:2308.08708): Aus wissenschaftlichen
  Bewusstseinstheorien abgeleitete Indikatoren zeigen kein bewusstes KI-System, aber auch keine
  offensichtliche technische Hürde, Systeme zu bauen, die diese Indikatoren erfüllen. [geprüft, Abstract]

### 4. Neuromodulation in künstlichen Netzen

- Miconi, Rawal, Clune und Stanley (ICLR 2019, arXiv:2002.10585, „Backpropamine“): Ein vom Netz
  selbst berechnetes Modulationssignal steuert die Hebb'sche Plastizität seiner Verbindungen. So
  ändern sich Gewichte auch nach dem Training. Neuromodulierte plastische LSTMs übertrafen
  Standard-LSTMs bei einer Sprachmodellierungsaufgabe. [geprüft, Abstract]
- Knowles, Bensemann, Benavides-Prado, Yogarajan, Witbrock, Dobbie und Chen (ICLR 2023 Tiny Papers,
  arXiv:2305.03232): Der Neuromodulation Gated Transformer setzt Neuromodulation multiplikativ in
  einen Transformer ein. Er erreichte den besten Mittelwert auf den SuperGLUE-Validierungssätzen,
  einzelne Datensätze schwanken. [geprüft, Abstract; kurze Workshop-Arbeit]

## Folgerungen für die Brutmaschine

1. Die Forschung trennt zwei Fragen. Wie Chemie Verhalten, Lernen und Gefühlszustände funktional
   steuert, ist gut beschrieben (Befunde 1 und 2). Warum dabei Erleben entsteht, erklärt keine
   bestätigte Theorie (Befund 3). Ein Modell in der Brutmaschine kann nur die erste Frage abbilden.
2. Eine Seele auf dieser Grundlage wäre ein kleiner Satz langsamer, globaler Zustandsgrößen nach dem
   Vorbild der Neuromodulatoren. Sie stellt die Verarbeitung eines Workers um (Marder) und setzt
   seine Lernparameter wie Zeitskala, Zufall und Aktualisierungsrate (Doya).
3. Vererbt würden Grundpegel und Empfindlichkeiten dieser Größen, also eine Reaktionsnorm
   (siehe research-wechselwirkung.md).
4. Ein Gefühl wäre in diesem Modell die Schätzung des Workers über seinen eigenen Zustand
   (Seth, Barrett). Es wirkt auf die Verarbeitung zurück.
5. Wechselwirkung: Urteile anderer Worker ändern die Zustandsgrößen eines Workers. Nach
   research-wechselwirkung.md soll diese Wechselwirkung Unterschiede belohnen statt angleichen.

## Offen

- Volltexte von Doya 2002 und Mei et al. 2022 lesen.
- Weitere Arbeiten zu Neuromodulation in großen Sprachmodellen suchen; bisher gefunden: Befund 4.
