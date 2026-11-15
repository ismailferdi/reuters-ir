STOPWORDS = set("""
a about above across after afterwards again against all almost alone along
already also although always am among amongst an and another any anybody
anyhow anyone anything anyway anywhere are around as aside at

be because become becomes becoming been before beforehand being below
beside besides between beyond both but by

can cannot cant can't could couldn't couldnt

dare dares daring did didn't didnt do does doesn't doesnt doing done don't
down during

each either else elsewhere enough even ever every everybody everyone
everything everywhere except

few for from further furthermore

had hadn't hadnt has hasn't hasnt have haven't havent having he he'd he'll
her here here's hers herself he's him himself his how how's however

i i'd i'll i'm i've if in indeed inside into is isn't isnt it it's its itself

just

least less lest let like likely

may me meanwhile might mine more moreover most mostly much must mustn't
mustnt my myself

neither never nevertheless next no nobody none noone nor not nothing
now nowhere

of off often on once one only onto or other others otherwise our ours
ourselves out outside over own

per perhaps please

rather re regarding

same several shall shan't shant she she'd she'll she's should shouldn't
shouldnt since so some somebody somehow someone something sometime
sometimes somewhat somewhere still such

than that that'll thatll that's thats the their theirs them themselves
then thence there thereafter thereby therefore therein there's thereupon
these they they'd they'll they're they've this those though through
throughout thru thus to together too toward towards

under underneath unless unlike until unto up upon us

very via

was wasn't wasnt we we'd we'll we're we've were weren't werent what
whatever what's when whence whenever where whereas whereby wherein
whereupon wherever whether which while whilst who whoever whom whose why
why's will with within without won't wont would wouldn't wouldnt

yet you you'd you'll your you're yours yourself yourselves you've

ain't arent aren't can't couldn't couldve could've didnt didn't doesnt
doesn't don't hadnt hadn't hasnt hasn't havent haven't isnt isn't
mightnt mightn't mustnt mustn't neednt needn't shant shan't shouldnt
shouldn't wasnt wasn't werent weren't wont won't wouldnt wouldn't
wouldve would've yall y'all yall'd y'all'd yall'll y'all'll yall're
y'all're yall've y'all've

actually anyhow anyways basically certainly clearly definitely entirely
especially exactly fairly frankly generally hopefully honestly literally
mainly maybe merely necessarily obviously occasionally particularly
possibly presumably probably quite simply specifically surely therefore
truly typically unfortunately ultimately usually
""".split())


_IRREGULAR_GROUPS = {
    "be": "am is are was were been being",
    "go": "goes went gone",
    "do": "does did done",
    "have": "has had",
    "say": "says said",
    "make": "made",
    "take": "takes took taken",
    "know": "knows knew known",
    "get": "gets got gotten",
    "give": "gives gave given",
    "find": "finds found",
    "think": "thinks thought",
    "tell": "tells told",
    "become": "becomes became",
    "show": "shows showed shown",
    "leave": "left",
    "feel": "feels felt",
    "put": "puts",
    "bring": "brings brought",
    "begin": "begins began begun",
    "keep": "keeps kept",
    "hold": "holds held",
    "write": "writes wrote written",
    "stand": "stands stood",
    "hear": "hears heard",
    "let": "lets",
    "mean": "means meant",
    "set": "sets",
    "meet": "meets met",
    "run": "runs ran",
    "pay": "pays paid",
    "sit": "sits sat",
    "speak": "speaks spoke spoken",
    "lead": "leads led",
    "read": "reads",
    "grow": "grows grew grown",
    "lose": "loses lost",
    "fall": "falls fell fallen",
    "send": "sends sent",
    "build": "builds built",
    "understand": "understands understood",
    "draw": "draws drew drawn",
    "break": "breaks broke broken",
    "spend": "spends spent",
    "cut": "cuts",
    "rise": "rises rose risen",
    "drive": "drives drove driven",
    "buy": "buys bought",
    "wear": "wears wore worn",
    "choose": "chooses chose chosen",
    "eat": "eats ate eaten",
    "drink": "drinks drank drunk",
    "sleep": "sleeps slept",
    "swim": "swims swam swum",
    "fly": "flies flew flown",
    "forget": "forgets forgot forgotten",
    "forgive": "forgives forgave forgiven",
    "steal": "steals stole stolen",
    "teach": "teaches taught",
    "catch": "catches caught",
    "fight": "fights fought",
    "seek": "seeks sought",
    "sell": "sells sold",
    "win": "wins won",
    "hang": "hangs hung hanged",
    "shine": "shines shone shined",
    "strike": "strikes struck stricken",
    "stick": "sticks stuck",
    "shoot": "shoots shot",
    "shut": "shuts",
    "deal": "deals dealt",
    "dig": "digs dug",
    "feed": "feeds fed",
    "freeze": "freezes froze frozen",
    "hurt": "hurts",
    "hit": "hits",
    "cost": "costs",
    "cast": "casts",
    "spread": "spreads",
    "burst": "bursts",
    "beat": "beats beaten",
    "bend": "bends bent",
    "bite": "bites bit bitten",
    "blow": "blows blew blown",
    "burn": "burns burnt burned",
    "cling": "clings clung",
    "creep": "creeps crept",
    "weep": "weeps wept",
    "sweep": "sweeps swept",
    "leap": "leaps leapt leaped",
    "prove": "proves proved proven",
    "sew": "sews sewed sewn",
    "sink": "sinks sank sunk",
    "slide": "slides slid",
    "smell": "smells smelt smelled",
    "spell": "spells spelt spelled",
    "spit": "spits spat",
    "spoil": "spoils spoilt spoiled",
    "spring": "springs sprang sprung",
    "string": "strings strung",
    "swear": "swears swore sworn",
    "tear": "tears tore torn",
    "throw": "throws threw thrown",
    "wake": "wakes woke woken",
    "withdraw": "withdraws withdrew withdrawn",
    "wind": "winds wound",
    "withstand": "withstands withstood",
    "arise": "arises arose arisen",
    "awake": "awakes awoke awoken",
    "bear": "bears bore borne born",
    "forbid": "forbids forbade forbidden",
    "grind": "grinds ground",
    "knit": "knits knitted",
    "mow": "mows mowed mown",
    "quit": "quits quitted",
    "shrink": "shrinks shrank shrunk shrunken",
    "sling": "slings slung",
    "thrust": "thrusts",
    "undergo": "undergoes underwent undergone",
    "undertake": "undertakes undertook undertaken",
    "weave": "weaves wove woven",
    "wring": "wrings wrung",
    "ride": "rides rode ridden",
    "ring": "rings rang rung",
    "sing": "sings sang sung",
    "lie": "lies lain",
    "lay": "lays laid",
    "hide": "hides hid hidden",
    "shake": "shakes shook shaken",
    "sting": "stings stung",
    "stink": "stinks stank stunk",
    "swing": "swings swung",
    "flee": "flees fled",
    "bleed": "bleeds bled",
    "breed": "breeds bred",
    "lend": "lends lent",
    "rend": "rends rent",
    "smite": "smites smote smitten",
    "shed": "sheds",
    "rid": "rids",
    "split": "splits",
    "slit": "slits",
    "wet": "wets wetted",
    "speed": "speeds sped speeded",
    "mislead": "misleads misled",
    "overcome": "overcomes overcame",
    "redo": "redoes redid redone",
    "undo": "undoes undid undone",
    "withhold": "withholds withheld",
    "overdo": "overdoes overdid overdone",
    "rebuild": "rebuilds rebuilt",

    "abide": "abides abode abided",
    "alight": "alights alit alighted",
    "babysit": "babysits babysat",
    "befall": "befalls befell befallen",
    "beget": "begets begot begotten",
    "behold": "beholds beheld",
    "beseech": "beseeches besought beseeched",
    "beset": "besets",
    "bespeak": "bespeaks bespoke bespoken",
    "bet": "bets betted",
    "bid": "bids bade bidden",
    "bind": "binds bound",
    "broadcast": "broadcasts",
    "browbeat": "browbeats browbeaten",
    "bust": "busts busted",
    "clothe": "clothes clothed clad",
    "crossbreed": "crossbreeds crossbred",
    "dwell": "dwells dwelt dwelled",
    "forecast": "forecasts",
    "foresee": "foresees foresaw foreseen",
    "foretell": "foretells foretold",
    "forsake": "forsakes forsook forsaken",
    "forgo": "forgoes forwent forgone",
    "gainsay": "gainsays gainsaid",
    "gird": "girds girt girded",
    "inlay": "inlays inlaid",
    "input": "inputs inputted",
    "inset": "insets",
    "interweave": "interweaves interwove interwoven",
    "mishear": "mishears misheard",
    "mislay": "mislays mislaid",
    "misread": "misreads",
    "misgive": "misgives misgave misgiven",
    "mistake": "mistakes mistook mistaken",
    "offset": "offsets",
    "outbid": "outbids",
    "outdo": "outdoes outdid outdone",
    "outgrow": "outgrows outgrew outgrown",
    "outrun": "outruns outran",
    "outsell": "outsells outsold",
    "outshine": "outshines outshone",
    "overdraw": "overdraws overdrew overdrawn",
    "overeat": "overeats overate overeaten",
    "overhang": "overhangs overhung",
    "overhear": "overhears overheard",
    "overlay": "overlays overlaid",
    "overpay": "overpays overpaid",
    "override": "overrides overrode overridden",
    "overshoot": "overshoots overshot",
    "oversleep": "oversleeps overslept",
    "overspend": "overspends overspent",
    "overtake": "overtakes overtook overtaken",
    "overthrow": "overthrows overthrew overthrown",
    "overrun": "overruns overran",
    "oversee": "oversees oversaw overseen",
    "partake": "partakes partook partaken",
    "preset": "presets",
    "proofread": "proofreads",
    "recast": "recasts",
    "remake": "remakes remade",
    "repay": "repays repaid",
    "reset": "resets",
    "retake": "retakes retook retaken",
    "rewrite": "rewrites rewrote rewritten",
    "rethink": "rethinks rethought",
    "retell": "retells retold",
    "resell": "resells resold",
    "rewind": "rewinds rewound",
    "typeset": "typesets",
    "underbid": "underbids",
    "undercut": "undercuts",
    "underfeed": "underfeeds underfed",
    "underlie": "underlies underlain",
    "undersell": "undersells undersold",
    "underspend": "underspends underspent",
    "underwrite": "underwrites underwrote underwritten",
    "unfreeze": "unfreezes unfroze unfrozen",
    "unlearn": "unlearns unlearnt unlearned",
    "unmake": "unmakes unmade",
    "unwind": "unwinds unwound",
    "unbind": "unbinds unbound",
    "unbend": "unbends unbent",
    "uphold": "upholds upheld",
    "upset": "upsets",
    "waylay": "waylays waylaid",
    "forswear": "forswears forswore forsworn",
    "bestride": "bestrides bestrode bestridden",
    "outlay": "outlays outlaid",
    "overcast": "overcasts",
    "miscast": "miscasts",
    "misunderstand": "misunderstands misunderstood",
    "underpay": "underpays underpaid",
    "overwrite": "overwrites overwrote overwritten",
    "sow": "sows sowed sown",
    "slay": "slays slew slain",
    "shear": "shears sheared shorn",
    "shave": "shaves shaved shaven",
    "shoe": "shoes shod shoed",
    "hew": "hews hewed hewn",
    "stride": "strides strode stridden",
    "strive": "strives strove striven",
    "thrive": "thrives throve thrived thriven",
    "strew": "strews strewed strewn",
    "swell": "swells swelled swollen",
    "tread": "treads trod trodden",
    "cleave": "cleaves clove cleft cloven",
    "melt": "melts molten",
    "sneak": "sneaks snuck sneaked",
    "dive": "dives dove dived",
    "plead": "pleads pled pleaded",
    "learn": "learns learnt learned",
    "dream": "dreams dreamt dreamed",
    "kneel": "kneels knelt kneeled",
    "light": "lights lit lighted",
    "lade": "lades laded laden",

    "child": "children",
    "man": "men",
    "woman": "women",
    "person": "people persons",
    "mouse": "mice",
    "goose": "geese",
    "tooth": "teeth",
    "foot": "feet",
    "ox": "oxen",
    "louse": "lice",
    "die": "dice",
    "analysis": "analyses",
    "basis": "bases",
    "crisis": "crises",
    "thesis": "theses",
    "axis": "axes",
    "index": "indices indexes",
    "matrix": "matrices matrixes",
    "vertex": "vertices",
    "appendix": "appendices appendixes",
    "cactus": "cacti cactuses",
    "fungus": "fungi funguses",
    "nucleus": "nuclei",
    "syllabus": "syllabi syllabuses",
    "radius": "radii",
    "stimulus": "stimuli",
    "alumnus": "alumni",
    "datum": "data",
    "medium": "media",
    "bacterium": "bacteria",
    "curriculum": "curricula",
    "memorandum": "memoranda memorandums",
    "spectrum": "spectra",
    "focus": "foci focuses",
    "octopus": "octopi octopuses",
    "formula": "formulae",
    "vertebra": "vertebrae",
    "larva": "larvae",
    "alga": "algae",
    "nebula": "nebulae",
    "antenna": "antennae",
    "criterion": "criteria",
    "phenomenon": "phenomena",
    "automaton": "automata",
    "stratum": "strata",
    "genus": "genera",
    "corpus": "corpora",
    "schema": "schemata",
    "stigma": "stigmata",
    "dogma": "dogmata",
    "enigma": "enigmata",
    "oasis": "oases",
    "parenthesis": "parentheses",
    "synopsis": "synopses",
    "hypothesis": "hypotheses",
    "diagnosis": "diagnoses",
    "prognosis": "prognoses",
    "ellipsis": "ellipses",
    "emphasis": "emphases",
    "paralysis": "paralyses",
    "neurosis": "neuroses",
    "psychosis": "psychoses",
    "synapse": "synapses",
    "synthesis": "syntheses",
    "wife": "wives",
    "knife": "knives",
    "life": "lives",
    "leaf": "leaves",
    "wolf": "wolves",
    "half": "halves",
    "shelf": "shelves",
    "calf": "calves",
    "loaf": "loaves",
    "thief": "thieves",
    "self": "selves",
    "elf": "elves",
    "scarf": "scarves scarfs",
    "hoof": "hooves hoofs",
    "dwarf": "dwarves dwarfs",
    "wharf": "wharves wharfs",
    "sheaf": "sheaves",
    "beef": "beeves",
    "brother": "brethren",
    "penny": "pence",

    "good": "better best",
    "bad": "worse worst",
    "far": "farther farthest further furthest",
    "little": "less least",
    "old": "elder eldest",
}


def _build_irregular(groups):
    """Build a form -> lemma dictionary from lemma -> forms groups."""
    result = {}
    for lemma, forms in groups.items():
        for form in forms.split():
            result[form] = lemma
    return result


IRREGULAR = _build_irregular(_IRREGULAR_GROUPS)


__all__ = ["STOPWORDS", "IRREGULAR"]
