from components.ui import html, COLORS


def architecture(focus, animate):
    groups = [8,10,8,6,1]
    positions = [[(96+191*i, 172+25*(j-(n-1)/2)) for j in range(n)] for i,n in enumerate(groups)]
    parts = ['<svg viewBox="0 0 960 370" width="100%" role="img" aria-label="Dense network from eight inputs to one Member score">']
    for i, layer in enumerate(positions[:-1]):
        for j,(x,y) in enumerate(layer):
            for k,(u,v) in enumerate(positions[i+1]):
                parts.append(f'<path d="M{x} {y} L{u} {v}" stroke="{COLORS[i]}" opacity=".17"/>')
                if animate and (j==len(layer)//2 and k%3==0):
                    parts.append(f'<circle r="3.5" fill="#e4fff6" opacity="0"><animateMotion path="M{x} {y} L{u} {v}" dur="3s" keyPoints="0;0;1;1" keyTimes="0;{.01+i*.24};{.25+i*.24};1" calcMode="linear" repeatCount="indefinite"/><animate attributeName="opacity" values="0;1;1;0" keyTimes="0;{.01+i*.24};{.25+i*.24};1" dur="3s" repeatCount="indefinite"/></circle>')
    for i,layer in enumerate(positions):
        color = COLORS[i]
        for x,y in layer:
            parts.append(f'<circle cx="{x}" cy="{y}" r="9" fill="{color if i==focus else "#122339"}" stroke="{color}" stroke-width="2"/>')
        label = ["Input","Hidden 1","Hidden 2","Hidden 3","Output"][i]
        detail = ["8 features","64 · ReLU","32 · ReLU","16 · ReLU","1 · Sigmoid"][i]
        params = [0,576,2080,528,17][i]
        parts.append(f'<g text-anchor="middle" font-size="18" fill="#cedaea"><text x="{x}" y="25">{label}</text><text x="{x}" y="322" fill="{color}">{detail}</text><text x="{x}" y="349" font-size="15">{params:,} parameters</text></g>')
    html("".join(parts)+"</svg>")
