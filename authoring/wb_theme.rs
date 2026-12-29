//! The native panel and Workbench registration share this design assignment.
pub const fn design_for(id: usize) -> &'static str {
    match id {
        1 | 12 | 15 | 23 | 48 | 50 | 64 | 95 => "studio-heritage-v1",
        10 | 14 | 28 | 46 | 74 | 119 | 139 | 148 => "japanese-industrial-v1",
        11 | 19 | 31 | 77 | 81 | 87 | 117 | 118 => "studio-digital-v1",
        8 | 25 | 26 | 60 | 65 | 85 | 120 | 138 => "scandinavian-portable-v1",
        20 | 22 | 38 | 72 | 91 | 108 | 140 | 144 => "west-coast-modular-v1",
        7 | 16 | 29 | 42 | 49 | 66 | 98 | 136 => "broadcast-desk-v1",
        24 | 37 | 40 | 44 | 47 | 76 | 90 | 114 => "rational-hifi-v1",
        43 | 70 | 73 | 84 | 92 | 146 | 147 | 149 => "split-flap-v1",
        4 | 13 | 27 | 34 | 54 | 94 | 121 | 130 => "mastering-rack-v1",
        9 | 59 | 80 | 102 | 105 | 106 | 145 => "deco-cabinet-v1",
        2 | 32 | 53 | 57 | 88 | 97 | 125 => "arcade-phosphor-v1",
        3 | 6 | 51 | 67 | 96 | 100 | 132 => "bench-instrument-v1",
        35 | 56 | 83 | 93 | 101 | 109 | 143 => "playroom-v1",
        5 | 21 | 33 | 63 | 86 | 111 | 124 => "darkroom-v1",
        36 | 41 | 58 | 69 | 103 | 104 | 107 => "kiln-ceramic-v1",
        17 | 52 | 62 | 68 | 78 | 99 | 123 => "nixie-lab-v1",
        39 | 61 | 79 | 89 | 122 | 126 | 150 => "field-radio-v1",
        18 | 45 | 71 | 82 | 112 | 128 | 137 => "cyanotype-v1",
        30 | 55 | 75 | 115 | 127 | 135 | 141 => "factory-control-v1",
        110 | 113 | 116 | 129 | 131 | 133 | 134 | 142 => "flight-deck-v1",
        _ => panic!("Atlas panel needs an audio design"),
    }
}
