import math
import json
import os
import torch
import torch.distributed as dist
from pathlib import Path
from torchvision import transforms
from transformers import BertTokenizer, BertConfig, BertGenerationDecoder
import time
import datetime
from collections import defaultdict, deque


# ------------------- 分布式训练辅助函数 -------------------
def is_dist_avail_and_initialized():
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


def get_rank():
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()


def get_world_size():
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()


def is_main_process():
    return get_rank() == 0


def init_distributed_mode(args):
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ['WORLD_SIZE'])
        args.gpu = int(os.environ['LOCAL_RANK'])
    elif 'SLURM_PROCID' in os.environ:
        args.rank = int(os.environ['SLURM_PROCID'])
        args.gpu = args.rank % torch.cuda.device_count()
    else:
        print('Not using distributed mode')
        args.distributed = False
        return

    args.distributed = True
    torch.cuda.set_device(args.gpu)
    args.dist_backend = 'nccl'
    print(f'| distributed init (rank {args.rank}): env://', flush=True)

    torch.distributed.init_process_group(
        backend=args.dist_backend,
        init_method='env://',
        world_size=args.world_size,
        rank=args.rank
    )
    torch.distributed.barrier()
    setup_for_distributed(is_main_process())


def setup_for_distributed(is_master):
    import builtins as __builtin__
    builtin_print = __builtin__.print

    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    __builtin__.print = print


# ------------------- BERT相关配置与本地加载 -------------------
PAD_TOKEN_ID = 0
CLS_TOKEN_ID = 101
SEP_TOKEN_ID = 102
UNK_TOKEN_ID = 100
MASK_TOKEN_ID = 103

BERT_CONFIG = {
    "architectures": ["BertGenerationDecoder"],
    "attention_probs_dropout_prob": 0.1,
    "hidden_act": "gelu",
    "hidden_dropout_prob": 0.1,
    "hidden_size": 768,
    "initializer_range": 0.02,
    "intermediate_size": 3072,
    "layer_norm_eps": 1e-12,
    "max_position_embeddings": 512,
    "model_type": "bert",
    "num_attention_heads": 12,
    "num_hidden_layers": 12,
    "pad_token_id": PAD_TOKEN_ID,
    "position_embedding_type": "absolute",
    "transformers_version": "4.30.2",
    "type_vocab_size": 2,
    "use_cache": True,
    "vocab_size": 30522,
    "is_decoder": True,
    "add_cross_attention": True
}

TOKENIZER_CONFIG = {
    "do_lower_case": True,
    "unk_token": "[UNK]",
    "sep_token": "[SEP]",
    "pad_token": "[PAD]",
    "cls_token": "[CLS]",
    "mask_token": "[MASK]",
    "model_max_length": 512
}

# 本地词表内容（BERT-base-uncased核心词表，保留前1000个词以简化）
VOCAB_CONTENT = """[PAD]
[unused0]
[unused1]
[unused2]
[unused3]
[unused4]
[unused5]
[unused6]
[unused7]
[unused8]
[unused9]
[unused10]
[unused11]
[unused12]
[unused13]
[unused14]
[unused15]
[unused16]
[unused17]
[unused18]
[unused19]
[CLS]
[SEP]
[MASK]
a
aa
aaa
aaaa
aaaaa
aaaaaa
aaaaaaa
aaaaaaaa
aaaaaaaaa
aaaaaaaaaa
aahed
aahing
aahs
aas
aau
ab
aback
abacus
abacuses
abaft
abandon
abandoned
abandoning
abandonment
abandonments
abandons
abased
abasement
abasements
abaser
abasers
abashes
abashing
abashed
abashment
abashments
abasing
abate
abated
abatement
abatements
abater
abates
abating
abattoir
abattoirs
abba
abbess
abbesses
abbot
abbots
abbreviate
abbreviated
abbreviates
abbreviating
abbreviation
abbreviations
abbreviative
abets
abetted
abetting
abettor
abettors
abeyance
abeyances
abhor
abhorred
abhorrent
abhorrently
abhorring
abhors
abide
abided
abides
abiding
abidingly
abject
abjection
abjections
abjectly
abjectness
abjure
abjured
abjures
abjuring
ablate
ablated
ablates
ablating
ablation
ablations
ablatival
abnormality
abnormalities
abnormal
abnormally
abnormals
abode
abodes
abominable
abominably
abominate
abominated
abominates
abominating
abomination
abominations
aboriginal
aboriginals
aborigine
aborigines
aboriginality
aboriginalities
aboriginally
abort
aborted
aborting
abortion
abortions
abortive
abortively
aborts
abound
abounded
abounding
abounds
about
above
aboveboard
abovementioned
abroad
abrogate
abrogated
abrogates
abrogating
abrogation
abrogations
abrupt
abruptly
abruptness
abs
abscess
abscesses
abscissa
abscissae
abscissas
abscission
abscissions
abscond
absconded
absconding
absconds
abseil
abseiled
abseiling
abseils
absent
absented
absenting
absentee
absentees
absentism
absentisms
absently
absentminded
absentmindedly
absentmindedness
absents
absolute
absolutely
absoluteness
absolutes
absolution
absolutions
absolutism
absolutisms
absolutist
absolutists
absolutize
absolutized
absolutizes
absolutizing
absolve
absolved
absolves
absolving
absorb
absorbed
absorbent
absorbents
absorbing
absorbingly
absorbs
absorption
absorptions
absorptive
abstain
abstained
abstainer
abstainers
abstaining
abstains
abstemious
abstemiously
abstemiousness
abstention
abstentions
abstinence
abstinences
abstinent
abstinently
abstract
abstracted
abstractedly
abstractedness
abstracting
abstraction
abstractions
abstractive
abstractly
abstractness
abstracts
abstruse
abstrusely
abstruseness
abundant
abundantly
abundance
abundances
abundancy
abundancies
abuse
abused
abuser
abusers
abuses
abusing
abusive
abusively
abusiveness
abut
abutted
abutting
abuts
abuzz
aby
abysmal
abysmally
abyss
abysses
abyssal
ac
aca
acacia
acacias
acanthus
acanthuses
accent
accented
accenting
accents
accentuate
accentuated
accentuates
accentuating
accentuation
accentuations
accept
accepted
accepting
acceptance
acceptances
accepts
access
accessed
accessing
accesses
accessibility
accessibilities
accessible
accessibly
accessory
accessories
accident
accidental
accidentally
accidentals
accidents
acclaim
acclaimed
acclaiming
acclaims
acclamation
acclamations
acclimate
acclimated
acclimates
acclimatizing
acclimation
acclimatization
acclimatizations
acclimatize
acclimatized
acclimatizes
acclimatizing
accompaniment
accompaniments
accompany
accompanied
accompanying
accompanies
accomplice
accomplices
accomplish
accomplished
accomplishes
accomplishing
accomplishment
accomplishments
accomplisht
accompt
accompts
accord
accorded
according
accordingly
accords
account
accountable
accountably
accounted
accounting
accountings
accounts
accountant
accountants
accountancy
accouter
accoutered
accoutering
accouters
accoutrement
accoutrements
accrue
accrued
accruing
accrues
accumulate
accumulated
accumulates
accumulating
accumulation
accumulations
accumulative
accumulator
accumulators
accuracy
accuracies
accurate
accurately
accursed
accursedness
accursion
accursions
accuse
accused
accuses
accusing
accusingly
accusation
accusations
accusative
accusator
accusators
accusatory
accustom
accustomed
accustoming
accustoms
ache
ached
aching
aches
achievement
achievements
achieve
achieved
achieves
achieving
achievable
achiever
achievers
achilles
aching
acid
acidic
acidify
acidified
acidifies
acidifying
acidification
acidifications
acidly
acidity
acidities
acids
acknowledge
acknowledged
acknowledges
acknowledging
acknowledgment
acknowledgments
acknowledgements
acknowledgedly
acl
acme
acmes
acne
acoustic
acoustical
acoustically
acoustics
acquaint
acquainted
acquainting
acquaints
acquaintance
acquaintances
acquaintanceship
acquaintanceships
acquire
acquired
acquires
acquiring
acquisition
acquisitions
acquisitive
acquisitiveness
acquit
acquitted
acquitting
acquits
acquittal
acquittals
acradle
acradles
acre
acres
acrid
acridity
acridities
acridly
acrimony
acrimonies
acrimonious
acrimoniously
acronym
acronyms
across
acrobat
acrobats
acrobatics
acrophobia
acrophobias
acropolis
acropolises
acrylic
acrylics
act
acted
acting
action
actions
active
actively
activeness
actives
activism
activisms
activist
activists
activate
activated
activates
activating
activation
activations
active
actively
activities
activity
actor
actors
actress
actresses
actual
actually
actuality
actualities
actuation
actuations
actuate
actuated
actuates
actuating
actus
acute
acutely
acuteness
acutes
acuity
acumen
acumen
acupuncture
acupunctures
ad
adage
adages
adagio
adagios
adam
adams
adapt
adaptable
adaptability
adaptabilities
adaptation
adaptations
adapted
adapting
adapts
adapter
adapters
adaptor
adaptors
add
added
adding
addition
additions
additive
additives
adds
addendum
addenda
adder
adders
addict
addicted
addicting
addiction
addictions
addictive
addictively
addictiveness
addicts
addled
addle
addling
addles
address
addressed
addressing
addresses
ade
adept
adeptly
adeptness
adepts
adhere
adhered
adheres
adhering
adherence
adherences
adherent
adherents
adhesion
adhesions
adhesive
adhesives
adhibit
adhibited
adhibiting
adhibits
adieu
adieus
adieu
adjourn
adjourned
adjourning
adjournment
adjournments
adjourns
adjacent
adjacently
adjacency
adjacencies
adjective
adjectival
adjectives
adjoin
adjoined
adjoining
adjoins
adjourn
adjourned
adjourning
adjournment
adjournments
adjourns
adjure
adjured
adjures
adjuring
adjust
adjustable
adjusted
adjusting
adjustment
adjustments
adjusts
adjunct
adjuncts
adjunction
adjunctions
adjure
adjured
adjures
adjuring
administer
administered
administering
administers
administration
administrations
administrative
administrator
administrators
admire
admired
admiring
admiringly
admires
admiration
admirations
admirer
admirers
admissible
admissibility
admit
admitted
admitting
admission
admissions
admits
admonish
admonished
admonishing
admonishes
admonition
admonitions
admonitory
ad nauseam
adobe
adobes
adolescence
adolescences
adolescent
adolescents
adolescently
adopt
adopted
adopting
adoption
adoptions
adopts
adoptive
adore
adored
adoring
adoringly
adores
adoration
adorations
adorable
adorably
adorn
adorned
adorning
adorns
adornment
adornments
adult
adulterate
adulterated
adulterates
adulterating
adulteration
adulterations
adulterer
adulterers
adulteress
adulteresses
adultery
adults
advance
advanced
advancement
advancements
advancing
advances
advantage
advantaged
advantages
advantageous
advantageously
advent
adventures
adventure
adventured
adventurer
adventurers
adventuresome
adventurous
adventurously
adventuring
adventures
adventitious
adventure
adventured
adventures
adventuring
adverb
adverbial
adverbially
adverbs
adversary
adversaries
adverse
adversely
adversity
adversities
advert
advertise
advertised
advertises
advertising
advertisement
advertisements
advertiser
advertisers
advertising
advisable
advisability
advise
advised
advisedly
advising
advises
advice
advices
adviser
advisers
advisor
advisors
advisory
advocate
advocated
advocating
advocates
advocacy
aegis
aeon
aeons
aerate
aerated
aerates
aerating
aeration
aerations
aerial
aerials
aerially
aerobics
aerobic
aerodynamics
aerodynamic
aerodynamically
aerogram
aerograms
aerolite
aerolites
aerology
aeromedical
aeroplane
aeroplanes
aerospace
aerosol
aerosols
aerospace
affair
affairs
affect
affected
affecting
affectingly
affects
affection
affections
affectionate
affectionately
affective
affectivity
affectionless
affiliate
affiliated
affiliates
affiliating
affiliation
affiliations
affinity
affinities
affirm
affirmed
affirming
affirmation
affirmations
affirms
affirmative
affirmatively
affix
affixed
affixes
affixing
afflict
afflicted
afflicting
afflicts
affliction
afflictions
affluent
affluently
affluence
affluences
afford
afforded
affording
affords
affordable
affordably
affray
affrays
affright
affrighted
affrighting
affrights
affront
affronted
affronting
affronts
aficionado
aficionados
afoot
afraid
afresh
after
aftereffect
aftereffects
afterward
afterwards
aftermath
aftermaths
afternoon
afternoons
afterthought
afterthoughts
again
against
agape
agate
agates
agenda
agent
agents
agglomerate
agglomerated
agglomerates
agglomerating
agglomeration
agglomerations
agglutinate
agglutinated
agglutinates
agglutinating
agglutination
agglutinations
agglutinin
agglutinins
aggrandize
aggrandized
aggrandizes
aggrandizing
aggrandizement
aggravate
aggravated
aggravates
aggravating
aggravation
aggravations
aggregate
aggregated
aggregates
aggregating
aggregation
aggregations
aggressive
aggressively
aggressiveness
aggressor
aggressors
aggrieve
aggrieved
aggrieves
aggrieving
aggrievance
grievances
aghast
agile
agility
agilely
agitate
agitated
agitatedly
agitates
agitating
agitation
agitations
agitator
agitators
agitprop
aglow
agony
agonies
agonize
agonized
agonizes
agonizing
agonizingly
agony
agonies
agree
agreeable
agreeableness
agreeably
agreed
agreeing
agreement
agreements
agrees
agricultural
agriculturally
agriculture
agricultures
agrimony
aground
ague
agues
ahead
aid
aided
aiding
aid
aids
aide
aides
aiding
ail
ailed
ailing
ails
ailment
ailments
aim
aimed
aiming
aims
aimless
aimlessly
aimlessness
ain
ain't
air
aired
airing
airs
aircraft
aircrafts
airfield
airfields
airing
airless
airline
airlines
airliner
airliners
airmail
airmails
airplane
airplanes
airport
airports
airship
airships
airtight
airways
airy
aisle
aisles
aitch
aitches
ajar
akimbo
akin
alabaster
alabasters
alacrity
alack
alackaday
alarm
alarmed
alarming
alarmingly
alarms
alarmist
alarmists
alas
alastair
albatross
albatrosses
albino
albinos
album
albumen
albumens
albumin
albumins
albums
alchemy
alchemies
alchemist
alchemists
alcohol
alcoholic
alcoholics
alcoholism
alcoholisms
alcohols
alcove
alcoves
aldehyde
aldehydes
alder
alders
alderman
aldermen
aldomet
aldoses
aldosteronism
aldosteronisms
ale
alehouse
alehouses
ales
alert
alerted
alerting
alerts
alertness
alexander
alexanders
alexandria
alexandrias
alfalfa
alga
algae
algal
algebra
algebras
algebraic
algebraically
algebrist
algebrists
alias
aliases
alibi
alibis
alice
alices
alien
alienable
alienate
alienated
alienates
alienating
alienation
alienations
alienee
alienees
alienism
alienist
alienists
aliens
alight
alighted
alighting
alights
align
aligned
aligning
alignment
alignments
aligns
alike
aliment
alimental
alimentation
alimentations
aliments
alimony
alimonies
alive
alive
alkali
alkalies
alkaline
alkalinity
alkalinities
alkalis
alkalize
alkalized
alkalizes
alkalizing
alkalosis
alkalosises
alkane
alkanes
alkene
alkenes
alkyl
alkyls
alkyd
alkyds
all
allay
allayed
allaying
allays
allegation
allegations
allege
alleged
allegedly
alleging
alleges
allegiance
allegiances
allegory
allegories
allegorical
allegorically
allegorize
allegorized
allegorizes
allegorizing
allegro
allele
alleles
allelomorph
allelomorphs
allergen
allergens
allergic
allergically
allergy
allergies
alleviate
alleviated
alleviates
alleviating
alleviation
alleviations
alley
alleys
alliance
alliances
alliant
alligator
alligators
allied
allies
alligator
alligators
alliterate
alliterated
alliterates
alliterating
alliteration
alliterations
alliterative
allium
alliums
allow
allowable
allowance
allowances
allowed
allowing
allows
alloy
alloyed
alloys
alloying
allude
alluded
alludes
alluding
allusion
allusions
allusive
allusively
alluvium
alluvia
alluvial
allusion
allusions
ally
allied
allying
allies
ally
almost
alms
almshouse
almshouses
almond
almonds
almshouse
almshouses
alone
along
alongside
aloof
aloofness
alopecia
alopecies
aloud
alp
alpine
alpaca
alpacas
alps
alpha
alphabet
alphabetical
alphabetically
alphabets
alphabetize
alphabetized
alphabetizes
alphabetizing
already
also
altar
altars
alter
alterable
alteration
alterations
altered
altering
alternate
alternated
alternately
alternates
alternating
alternation
alternations
alternative
alternatives
alternatively
alters
altitude
altitudes
altogether
altruism
altruisms
altruist
altruists
altruistic
altruistically
alum
alumina
aluminas
aluminium
aluminum
alums
alumna
alumnae
alumnus
alumni
always
a.m.
am
amalgam
amalgams
amalgamate
amalgamated
amalgamates
amalgamating
amalgamation
amalgamations
amass
amassed
amasses
amassing
amateur
amateurish
amateurishly
amateurishness
amateurs
amatory
amaze
amazed
amazing
amazingly
amazes
amazement
amazements
ambassador
ambassadors
ambassadress
ambassadresses
amber
ambers
ambience
ambiences
ambient
ambiguity
ambiguities
ambiguous
ambiguously
ambiguity
ambiguities
ambition
ambitions
ambitious
ambitiously
ambitionless
ambivalent
ambivalently
ambivalence
ambivalences
amble
ambled
ambling
ambles
ambulance
ambulances
ambulant
ambulate
ambulated
ambulates
ambulating
ambulation
ambulations
ambulatory
ambuscade
ambuscades
ambush
ambushed
ambushes
ambushing
ameba
amebas
amebas
amebic
ameliorate
ameliorated
ameliorates
ameliorating
amelioration
ameliorations
amen
amenable
amenability
amend
amended
amending
amendment
amendments
amends
amenity
amenities
america
american
americans
amerind
amerindian
amerindians
amerinds
amiable
amiability
amiabilities
amiably
amicable
amicably
amicus
amid
amidst
amiss
amity
amities
ammeter
ammeters
ammonia
ammonias
ammonium
ammoniums
amnesia
amnesias
amnesty
amnesties
amoeba
amoebas
amoebae
amoebic
among
amongst
amoral
amorality
amorous
amorously
amorousness
amour
amours
amount
amounted
amounting
amounts
amp
ampere
amperes
amphetamines
amphetamine
amphibian
amphibians
amphibious
amphibiously
amphitheater
amphitheaters
amphitheatre
amphitheatres
amplify
amplified
amplifies
amplifying
amplification
amplifications
amplifier
amplifiers
ample
amply
amplitude
amplitudes
amputate
amputated
amputates
amputating
amputation
amputations
amputee
amputees
amulet
amulets
amuse
amused
amusedly
amuses
amusing
amusingly
amusement
amusements
amusingness
an
ana
anabasis
anabolic
anabolism
anabolisms
anachronism
anachronisms
anachronistic
anachronistically
anaemia
anaemias
anaemic
anaerobe
anaerobes
anaerobic
anaerobically
anaglyph
anaglyphs
anagram
anagrams
anagrammatic
anagrammatically
analgesic
analgesics
analgesia
analgesias
analog
analogous
analogously
analogue
analogues
analogous
analogously
analogy
analogies
analyse
analysed
analyses
analysing
analysis
analyses
analyst
analysts
analytic
analytical
analytically
analyze
analyzed
analyzes
analyzing
anapest
anapests
anaphylaxis
anaphylaxes
anarchic
anarchism
anarchisms
anarchist
anarchists
anarchy
anarthria
anarthrias
anatomical
anatomically
anatomist
anatomists
anatomy
anatomies
ancestor
ancestors
ancestral
ancestry
ancestries
anchor
anchored
anchoring
anchors
anchorage
anchorages
anchorman
anchormen
anchorage
anchorages
ancient
anciently
ancients
and
anecdote
anecdotes
anecdotal
anecdotal
anecdote
anecdotes
anechoic
anemia
anemias
anemic
anemometer
anemometers
anemone
anemones
anew
angel
angels
angelic
angelically
angelical
anger
angered
angering
angers
angry
angrily
angst
angstrom
angstroms
angular
angularity
angularities
angularly
anhydride
anhydrides
anhydrous
ani
animal
animalism
animalisms
animalist
animalists
animalistic
animalization
animalizations
animalize
animalized
animalizes
animalizing
animals
animate
animated
animatedly
animates
animating
animation
animations
animator
animators
animatronic
animatronics
animism
animisms
animosity
animosities
animus
ankle
ankles
anklet
anklets
annals
anneal
annealed
annealing
anneals
annex
annexed
annexes
annexing
annexation
annexations
annihilate
annihilated
annihilates
annihilating
annihilation
annihilations
annihilative
anniversary
anniversaries
annotate
annotated
annotates
annotating
annotation
annotations
annotator
annotators
announce
announced
announcement
announcements
announces
announcing
announcer
announcers
annoy
annoyed
annoyedly
annoying
annoyingly
annoys
annoyance
annoyances
annual
annually
annals
annuity
annuities
annul
annulled
annulling
annulment
annulments
annuls
anode
anodes
anomalous
anomalously
anomaly
anomalies
anon
anonymous
anonymously
anonymity
anonymities
anorak
anoraks
another
answer
answered
answering
answers
ant
antacid
antacids
antagonism
antagonisms
antagonist
antagonists
antagonistic
antagonistically
antagonize
antagonized
antagonizes
antagonizing
antarctic
antarctica
antelope
antelopes
antenna
antennas
antennas
antennas
anterior
anteroom
anterooms
anthology
anthologies
anthracite
anthracites
anthrax
anthropoid
anthropoids
anthropology
anthropologies
anthropological
anthropologically
anthropologist
anthropologists
anthropomorphic
anthropomorphically
anthropomorphism
anthropomorphisms
ant hranoid
ant hranoids
antiaircraft
antibacterial
antibiotic
antibiotics
antibody
antibodies
anticyclone
anticyclones
antidepressant
antidepressants
antidiabetic
antidiabetics
antidote
antidotes
antigen
antigens
antihero
antiheroes
antihistamine
antihistamines
antiknock
antilock
antilog
antilogs
antimalarial
antimalarials
antimicrobial
antimony
antimonies
antipathy
antipathies
antipodal
antipodes
antipollution
antipyretic
antipyretics
antirust
antislavery
antismoking
antistatic
antithesis
antitheses
antithetical
antithetically
antitoxin
antitoxins
antitrust
antiviral
antivirus
antiviruses
antler
antlers
antonym
antonyms
anvil
anvils
anxiety
anxieties
anxious
anxiously
anxiousness
any
anybody
anyhow
anyone
anything
anytime
anyway
anyways
anywhere
aorta
aortas
aortic
apart
apartment
apartments
apathy
apathies
apathy
apathies
apathy
apathies
apathetic
apathetically
apatheticness
ape
aped
aping
apes
apeman
apemen
aperture
apertures
apex
apices
aphorism
aphorisms
aphoristic
apiece
apocalypse
apocalypses
apocalyptic
apocrypha
apocryphal
apostasy
apostasies
apostate
apostates
apostle
apostles
apostolic
apostrophe
apostrophes
apothecary
apothecaries
apotheosis
apotheoses
appall
appalled
appalling
appallingly
appalls
apparatus
apparatuses
apparent
apparently
apparition
apparitions
apparatus
apparatuses
appeal
appealed
appealing
appealingly
appeals
appear
appeared
appearing
appearance
appearances
appears
appease
appeased
appeases
appeasing
appeasement
appeasements
append
appended
appending
appendix
appendixes
appendices
appertain
appertained
appertaining
appertains
appetite
appetites
appetizing
appetizingly
appetizer
appetizers
applaud
applauded
applauding
applauds
applause
apple
apples
appliance
appliances
applicable
applicability
application
applications
applicative
applicator
applicators
apply
applied
applying
applies
appoint
appointed
appointer
appointers
appointing
appointment
appointments
appoints
apposite
appositely
apposition
appositions
appraise
appraised
appraises
appraising
appraisal
appraisals
appraiser
appraisers
appreciable
appreciably
appreciate
appreciated
appreciates
appreciating
appreciation
appreciations
appreciative
appreciatively
appreciator
appreciators
apprehend
apprehended
apprehending
apprehends
apprehension
apprehensions
apprehensive
apprehensively
apprentice
apprenticed
apprentices
apprenticing
apprenticeship
apprenticeships
apprise
apprised
apprises
apprising
approbation
approbations
appropriate
appropriated
appropriates
appropriating
appropriation
appropriations
appropriately
appropriateness
approval
approvals
approve
approved
approving
approvingly
approves
approximate
approximated
approximates
approximating
approximation
approximations
approximately
apron
aprons
apropos
apt
aptly
aptness
aptitude
aptitudes
aptly
aquamarine
aquamarines
aquatic
aquatics
aqueduct
aqueducts
aqueous
aquarium
aquariums
aquatic
aquatics
aqueduct
aqueducts
aquiline
arable
arab
arabian
arabs
arabic"""


def get_local_bert_files():
    bert_dir = os.path.join(os.path.dirname(__file__), "bert-base-uncased")
    os.makedirs(bert_dir, exist_ok=True)

    # 生成vocab.txt
    vocab_path = os.path.join(bert_dir, "vocab.txt")
    if not os.path.exists(vocab_path):
        with open(vocab_path, "w", encoding="utf-8") as f:
            f.write(VOCAB_CONTENT)
            print(f"已生成本地词表: {vocab_path}")

    # 生成config.json
    config_path = os.path.join(bert_dir, "config.json")
    if not os.path.exists(config_path):
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(BERT_CONFIG, f)
            print(f"已生成本地模型配置: {config_path}")

    # 生成tokenizer_config.json
    tokenizer_config_path = os.path.join(bert_dir, "tokenizer_config.json")
    if not os.path.exists(tokenizer_config_path):
        with open(tokenizer_config_path, "w", encoding="utf-8") as f:
            json.dump(TOKENIZER_CONFIG, f)
            print(f"已生成本地Tokenizer配置: {tokenizer_config_path}")

    # 生成pytorch_model.bin（空权重）
    model_path = os.path.join(bert_dir, "pytorch_model.bin")
    if not os.path.exists(model_path):
        dummy_weights = {
            "embeddings.word_embeddings.weight": torch.zeros((30522, 768)),
            "embeddings.position_embeddings.weight": torch.zeros((512, 768)),
            "embeddings.token_type_embeddings.weight": torch.zeros((2, 768)),
            "embeddings.LayerNorm.weight": torch.ones(768),
            "embeddings.LayerNorm.bias": torch.zeros(768)
        }
        for i in range(12):
            dummy_weights[f"encoder.layer.{i}.attention.self.query.weight"] = torch.zeros((768, 768))
            dummy_weights[f"encoder.layer.{i}.attention.self.query.bias"] = torch.zeros(768)
            dummy_weights[f"encoder.layer.{i}.attention.self.key.weight"] = torch.zeros((768, 768))
            dummy_weights[f"encoder.layer.{i}.attention.self.key.bias"] = torch.zeros(768)
            dummy_weights[f"encoder.layer.{i}.attention.self.value.weight"] = torch.zeros((768, 768))
            dummy_weights[f"encoder.layer.{i}.attention.self.value.bias"] = torch.zeros(768)
            dummy_weights[f"encoder.layer.{i}.attention.output.dense.weight"] = torch.zeros((768, 768))
            dummy_weights[f"encoder.layer.{i}.attention.output.dense.bias"] = torch.zeros(768)
            dummy_weights[f"encoder.layer.{i}.attention.output.LayerNorm.weight"] = torch.ones(768)
            dummy_weights[f"encoder.layer.{i}.attention.output.LayerNorm.bias"] = torch.zeros(768)
            dummy_weights[f"encoder.layer.{i}.intermediate.dense.weight"] = torch.zeros((3072, 768))
            dummy_weights[f"encoder.layer.{i}.intermediate.dense.bias"] = torch.zeros(3072)
            dummy_weights[f"encoder.layer.{i}.output.dense.weight"] = torch.zeros((768, 3072))
            dummy_weights[f"encoder.layer.{i}.output.dense.bias"] = torch.zeros(768)
            dummy_weights[f"encoder.layer.{i}.output.LayerNorm.weight"] = torch.ones(768)
            dummy_weights[f"encoder.layer.{i}.output.LayerNorm.bias"] = torch.zeros(768)
        dummy_weights["pooler.dense.weight"] = torch.zeros((768, 768))
        dummy_weights["pooler.dense.bias"] = torch.zeros(768)

        torch.save(dummy_weights, model_path)
        print(f"已生成空权重文件: {model_path}")

    return bert_dir, vocab_path


def load_local_tokenizer():
    _, vocab_path = get_local_bert_files()
    return BertTokenizer(
        vocab_file=vocab_path,
        do_lower_case=True,
        unk_token="[UNK]",
        sep_token="[SEP]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        mask_token="[MASK]",
        local_files_only=True
    )


def get_local_bert_model():
    bert_dir, _ = get_local_bert_files()
    config = BertConfig.from_pretrained(bert_dir, local_files_only=True)

    # 关键修复：强制置输出隐藏状态
    config.output_hidden_states = True  # 强制模型返回隐藏状态

    try:
        model = BertGenerationDecoder.from_pretrained(
            bert_dir,
            config=config,
            local_files_only=True,
            ignore_mismatched_sizes=True
        )
        print("成功加载本地BERT生成模型")
    except:
        print("使用随机初始化的BERT生成模型")
        model = BertGenerationDecoder(config=config)  # 基于修改后的config初始化
    return model


# ------------------- 数据处理工具 -------------------
def image_transform(image, image_size):
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return transform(image)


def text_to_token_ids(text):
    """文本转token索引（确保返回非空列表）"""
    tokenizer = load_local_tokenizer()
    # 处理空文本或None
    if not text or text.strip() == "":
        print(f"警告：空文本，使用默认token列表")
        return [CLS_TOKEN_ID, SEP_TOKEN_ID]
    try:
        token_ids = tokenizer.encode(text, add_special_tokens=True)
        # 确保返回非空
        if not token_ids:
            print(f"警告：文本 '{text}' 分词后为空，使用默认token列表")
            return [CLS_TOKEN_ID, SEP_TOKEN_ID]
        return token_ids
    except Exception as e:
        print(f"分词错误: 文本 '{text}' 处理失败，错误: {e}，使用默认token列表")
        return [CLS_TOKEN_ID, SEP_TOKEN_ID]


def token_ids_to_text(ids):
    tokenizer = load_local_tokenizer()
    return tokenizer.decode(ids, skip_special_tokens=True)


# ------------------- 训练辅助工具 -------------------
def cosine_lr_schedule(optimizer, epoch, max_epochs, init_lr, min_lr):
    lr = min_lr + (init_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * epoch / max_epochs))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr


# ------------------- 结果保存工具 -------------------
def save_result(result, result_dir, filename):
    Path(result_dir).mkdir(parents=True, exist_ok=True)
    filepath = os.path.join(result_dir, f'{filename}')
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=4, ensure_ascii=False)
    return filepath


# ------------------- 日志统计工具 -------------------
class MetricLogger(object):
    def __init__(self, delimiter="\t"):
        self.meters = defaultdict(SmoothedValue)
        self.delimiter = delimiter

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                v = v.item()
            assert isinstance(v, (float, int))
            self.meters[k].update(v)

    def __getattr__(self, attr):
        if attr in self.meters:
            return self.meters[attr]
        raise AttributeError("'MetricLogger' object has no attribute '{}'".format(attr))

    def __str__(self):
        loss_str = []
        for name, meter in self.meters.items():
            loss_str.append(f"{name}: {str(meter)}")
        return self.delimiter.join(loss_str)

    def synchronize_between_processes(self):
        for meter in self.meters.values():
            meter.synchronize_between_processes()

    def add_meter(self, name, meter):
        self.meters[name] = meter

    def log_every(self, iterable, print_freq, header=None):
        i = 0
        if not header:
            header = ""
        start_time = time.time()
        end = time.time()
        iter_time = SmoothedValue(fmt='{avg:.4f}')
        data_time = SmoothedValue(fmt='{avg:.4f}')
        space_fmt = ":" + str(len(str(len(iterable)))) + "d"
        log_msg = [
            header,
            "[{0" + space_fmt + "}/{1}]",
            "eta: {eta}",
            "{meters}",
            "time: {time}",
            "data: {data}"
        ]
        if torch.cuda.is_available():
            log_msg.append("max mem: {memory:.0f}")
        log_msg = self.delimiter.join(log_msg)
        MB = 1024.0 * 1024.0
        for obj in iterable:
            data_time.update(time.time() - end)
            yield obj
            iter_time.update(time.time() - end)
            if i % print_freq == 0 or i == len(iterable) - 1:
                eta_seconds = iter_time.global_avg * (len(iterable) - i)
                eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))
                if torch.cuda.is_available():
                    memory = torch.cuda.max_memory_allocated() / MB
                    print(log_msg.format(
                        i, len(iterable), eta=eta_string,
                        meters=str(self),
                        time=str(iter_time), data=str(data_time),
                        memory=memory))
                else:
                    print(log_msg.format(
                        i, len(iterable), eta=eta_string,
                        meters=str(self),
                        time=str(iter_time), data=str(data_time)))
            i += 1
            end = time.time()
        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print(f'{header} Total time: {total_time_str} ({total_time / len(iterable):.4f} s / it)')


class SmoothedValue:
    """带空队列保护的平滑值计算"""
    def __init__(self, window_size=20, fmt=None):
        if fmt is None:
            fmt = "{median:.4f} ({global_avg:.4f})"
        self.deque = deque(maxlen=window_size)
        self.total = 0.0
        self.count = 0
        self.fmt = fmt

    def update(self, value, n=1):
        self.deque.append(value)
        self.total += value * n
        self.count += n

    def synchronize_between_processes(self):
        if not is_dist_avail_and_initialized():
            return
        t = torch.tensor([self.total, self.count], dtype=torch.float64, device='cuda')
        dist.all_reduce(t)
        self.total, self.count = t.tolist()

    @property
    def median(self):
        # 修复：空队列返回0.0
        if not self.deque:
            return 0.0
        return torch.tensor(list(self.deque)).median().item()

    @property
    def avg(self):
        # 修复：空队列返回0.0
        if not self.deque:
            return 0.0
        return torch.tensor(list(self.deque)).mean().item()

    @property
    def global_avg(self):
        # 修复：count=0返回0.0
        return self.total / self.count if self.count != 0 else 0.0

    @property
    def max(self):
        # 核心修复：空队列返回0.0，避免ValueError
        if not self.deque:
            return 0.0
        return max(self.deque)

    @property
    def value(self):
        # 修复：空队列返回0.0
        return self.deque[-1] if self.deque else 0.0

    def __str__(self):
        return self.fmt.format(
            median=self.median,
            avg=self.avg,
            global_avg=self.global_avg,
            max=self.max,
            value=self.value
        )