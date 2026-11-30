# Recherche: Definitionen von Leben, Minimalmodelle und Leben im Rechner

Stand: 30. November 2026. Geprüft heißt: Titel, Autoren und Kernaussage am Abstract gelesen.
Folgerungen für die Brutmaschine stehen getrennt; sie sind aus den Befunden abgeleitet und stehen
so in keiner Quelle.

## Fragen

1. Wie definiert die Forschung Leben, und wie fest stehen diese Definitionen?
2. Welche Minimalmodelle beschreiben, was ein System mindestens braucht, um zu leben?
3. Was ist experimentell und im Rechner gelungen?
4. Welche physikalischen Ansätze erklären, warum lebende Systeme entstehen und sich erhalten?
5. Was davon fehlt der Brutmaschine?

## Befunde

### 1. Definitionen

- Benner 2010 (Astrobiology 10(10):1021–1030, doi:10.1089/ast.2010.0524): Jede Definition hängt
  an einer Theorie des Lebens. Verbreitet ist die Definition als „sich selbst erhaltendes
  chemisches System, das darwinsche Evolution durchlaufen kann“. Benner erörtert, dass auch sie
  sich ändern müsste, sobald Arten auftreten, die über darwinsche Evolution hinausgehen.
  [geprüft, Abstract]
- Griesemer 2015 (J. Theor. Biol. 381:23–28, doi:10.1016/j.jtbi.2015.05.016) liest Gántis
  Lebenskriterien eher als heuristischen Weg zu einer exakten theoretischen Biologie denn als
  Definition von Leben und benennt Probleme jeder Definition. [geprüft, Abstract]

### 2. Minimalmodelle

- Autopoiese: Varela, Maturana und Uribe 1974 (Currents in Modern Biology 5(4):187–196,
  doi:10.1016/0303-2647(74)90031-8) beschreiben die Organisation lebender Systeme und geben ein
  Modell dafür. [nur Titel und Angaben geprüft; PubMed führt keinen Abstract]
- Chemoton: Gántis Modell einer minimalen Zelle besteht aus drei stöchiometrisch gekoppelten
  autokatalytischen Teilsystemen: einem Stoffwechsel, einer Vorlagen-Replikation und einer
  Membran, die beide umschließt (Van Segbroeck, Nowé und Lenaerts 2009, Artificial Life
  15(2):213–226, doi:10.1162/artl.2009.15.2.15203). In ihrer stochastischen Simulation erreicht
  das Chemoton nach kurzer Einschwingzeit eine feste Teilungszeit. [geprüft, Abstract]

### 3. Was gelungen ist

- Im Labor: Lincoln und Joyce 2009 (Science 323:1229–1232, doi:10.1126/science.1167856) bauten
  zwei RNA-Enzyme, die sich gegenseitig synthetisieren, ohne Proteine und ohne anderes
  biologisches Material. Die Menge verdoppelt sich etwa stündlich und lässt sich beliebig lange
  fortsetzen. Im Wettbewerb um Substrate entstanden rekombinante Replikatoren, die die Population
  übernahmen. [geprüft, Abstract]
- Im Rechner: Lenski, Ofria, Pennock und Adami 2003 (Nature 423:139–144, doi:10.1038/nature01568)
  ließen digitale Organismen sich selbst kopieren, mutieren und konkurrieren. Komplexe logische
  Funktionen entstanden aus einfacheren, wenn diese ebenfalls belohnt wurden. Manche Mutationen,
  die zunächst schadeten, wurden zu Zwischenschritten. [geprüft, Abstract]
- Offen: Die Erfindungskraft des Lebens heißt in der Artificial-Life-Forschung offene Evolution
  (open-ended evolution). Sie unterscheidet Lebendes am deutlichsten von Nichtlebendem und ist
  ein zentrales, ungelöstes Thema des Feldes (Packard, Bedau, Channon, Ikegami, Rasmussen, Stanley
  und Taylor 2019, Artificial Life 25(2):93–103, doi:10.1162/artl_a_00291). [geprüft, Abstract]

### 4. Physikalische Ansätze

- England 2013 (J. Chem. Phys. 139:121923, doi:10.1063/1.4818538): Selbstreplikation erzeugt
  zwangsläufig Entropie. England leitet eine Untergrenze der Wärme ab, die ein Replikator
  abgeben muss; sie hängt von Wachstumsrate, innerer Entropie und Haltbarkeit ab.
  [geprüft, Abstract]
- Friston 2013 (J. R. Soc. Interface 10:20130475, doi:10.1098/rsif.2013.0475): Ein heuristischer
  Beweis und Simulationen legen nahe, dass Selbstorganisation in jedem ergodischen
  Zufallssystem mit einer Markov-Decke entsteht. Die inneren Zustände minimieren dann scheinbar
  eine freie Energie, dieselbe Größe wie bei bayesscher Inferenz. Sie verhalten sich, als
  modellierten sie ihre Welt und handelten, um sich zu erhalten. Das führt zu Homöostase und
  einer einfachen Form der Autopoiese. [geprüft, Abstract]
- Das schließt an die Interozeption an: Gefühl als Modell des eigenen Zustands
  (`../seelen-modell/research-chemie-erleben.md`, Befund 2).

## Folgerungen für die Brutmaschine

1. Die Brutmaschine hat die darwinsche Seite: Vererbung, Variation, Auslese. Sie ist darin den
   digitalen Organismen von Lenski et al. 2003 ähnlich, mit einem Unterschied: Dort kopieren sich
   die Programme selbst und konkurrieren um Rechenzeit. In der Brutmaschine kopiert und bewertet
   die Maschine von außen nach einem vorgegebenen Ziel.
2. Ihr fehlt der Selbsterhalt: Stoffwechsel, Grenze und Selbstreproduktion, wie sie Chemoton und
   Autopoiese beschreiben.
3. Friston 2013 verbindet Selbsterhalt mit Inferenz über den eigenen Zustand. Der
   Modulationszustand aus `../seelen-modell/spec-neuromodulation.md` ist ein solcher innerer
   Zustand. In der Brutmaschine dient er aber dem Ziel von außen, nicht dem Erhalt des Workers.
4. Ein Strang „Leben erklären“ bräuchte Individuen, die sich selbst erhalten und vermehren, um
   eine knappe Ressource konkurrieren und kein von außen gesetztes Ziel haben. Ob dabei offene
   Evolution entsteht, ist die zentrale offene Frage des Feldes.

## Offen

- Varela, Maturana und Uribe 1974 im Volltext lesen.
- Gántis Originalwerk zum Chemoton lesen; hier nur über Sekundärquellen.
- Joyces Originalformulierung der Definition aufsuchen; hier nur über Benner 2010.
- Tierra (Ray) und Avida als Vorbilder für einen eigenen Strang prüfen.
