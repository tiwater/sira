% ieeeconf.cls — IEEE RAS Conference Two-Column Class (Letter, 10pt, Double-Column)
% Configured for IEEE/RSJ IROS / ICRA submissions (top=57pt, bottom=43pt, side=48pt, colsep=18pt).
% Compatible with offline Tectonic (XeTeX) and PaperPlaza pdfLaTeX.
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{ieeeconf}[2026/12/04 IEEE RAS Two-Column Conference Class]

\DeclareOption*{\PassOptionsToClass{\CurrentOption}{article}}
\ProcessOptions\relax
\LoadClass[11pt]{article}

\newcommand{\IEEEoverridecommandlockouts}{}
\newcommand{\overrideIEEEmargins}{}

% Official IEEE RAS Letter Two-Column Margins (57pt top, 43pt bottom, 48pt left/right)
\RequirePackage[
  paperwidth=8.5in,
  paperheight=11.0in,
  top=57pt,
  bottom=43pt,
  left=48pt,
  right=48pt,
  columnsep=18pt,
  twocolumn
]{geometry}

\RequirePackage[T1]{fontenc}
\RequirePackage[utf8]{inputenc}
\RequirePackage[sc]{mathpazo}
\RequirePackage[scaled=0.90]{helvet}
\RequirePackage[scaled=0.84]{inconsolata}
\RequirePackage{microtype}

\RequirePackage[table]{xcolor}
\RequirePackage{amsmath,amssymb,amsfonts}
\RequirePackage{booktabs,multirow,tabularx,array}
\RequirePackage{graphicx}
\RequirePackage{enumitem}
\RequirePackage{titlesec}
\RequirePackage{caption}
\RequirePackage{tikz}
\usetikzlibrary{arrows.meta,positioning,fit,backgrounds,calc}
\RequirePackage[numbers,sort&compress]{natbib}
\RequirePackage{xurl}

\definecolor{traxink}{HTML}{1A1F29}
\definecolor{traxaccent}{HTML}{1B5E7A}
\definecolor{traxmuted}{HTML}{5F6C7B}
\definecolor{traxrule}{HTML}{D0D7DE}
\definecolor{traxbg}{HTML}{F7F9FB}
\definecolor{traxrow}{HTML}{F0F6FA}
\definecolor{traxgreen}{HTML}{1E6B45}
\definecolor{traxgreenbg}{HTML}{F2FAF5}
\definecolor{traxamber}{HTML}{9A5B13}
\definecolor{traxamberbg}{HTML}{FDF8F0}

\RequirePackage[
  colorlinks=true,
  linkcolor=traxaccent,
  citecolor=traxaccent,
  urlcolor=traxaccent
]{hyperref}

\pagestyle{empty}
\AtBeginDocument{\small\sloppy}
\setlength{\parindent}{1.0em}
\setlength{\parskip}{0pt}
\setlength{\textfloatsep}{7pt plus 2pt minus 2pt}
\setlength{\dbltextfloatsep}{8pt plus 2pt minus 2pt}
\setlength{\floatsep}{6pt plus 2pt minus 2pt}
\setlength{\intextsep}{6pt plus 2pt minus 2pt}
\setlist[itemize]{leftmargin=1.25em, itemsep=1pt, topsep=2pt, parsep=0pt}
\setlist[enumerate]{leftmargin=1.4em, itemsep=1pt, topsep=2pt, parsep=0pt}

% IEEE RAS Roman-Numeral Section & Lettered Subsection Styling
\renewcommand{\thesection}{\Roman{section}}
\renewcommand{\thesubsection}{\Alph{subsection}}
\titleformat{\section}{\normalfont\small\scshape\centering\bfseries}{\thesection.}{0.5em}{}
\titlespacing*{\section}{0pt}{7pt plus 2pt minus 1pt}{3.5pt plus 1pt}
\titleformat{\subsection}{\normalfont\small\itshape}{\thesubsection.}{0.45em}{}
\titlespacing*{\subsection}{0pt}{5.5pt plus 1.5pt minus 1pt}{2.5pt plus 1pt}
\titleformat{\paragraph}[runin]{\normalfont\small\bfseries}{}{0pt}{}[.]
\titlespacing*{\paragraph}{0pt}{3pt plus 1pt}{0.45em}

\captionsetup[figure]{font=footnotesize, labelfont=bf, name=Fig., labelsep=period, skip=4pt}
\captionsetup[table]{font=footnotesize, labelfont={bf,sc}, labelsep=newline, justification=centering, skip=3pt}
\renewcommand{\thetable}{\Roman{table}}

% Compact IEEE Abstract & Keywords
\renewenvironment{abstract}{%
  \footnotesize\noindent\textbf{Abstract---}\ignorespaces
}{\par\vspace{3pt}}
\newenvironment{keywords}{%
  \footnotesize\noindent\textbf{Index Terms---}\ignorespaces
}{\par\vspace{4pt}}

% IEEE Two-Column Title Block
\makeatletter
\renewcommand{\maketitle}{%
  \twocolumn[%
    \begin{@twocolumnfalse}%
      \vspace*{2pt}%
      \begin{center}%
        {\LARGE\bfseries \@title \par}%
        \vspace{8pt}%
        {\large \@author \par}%
        \vspace{10pt}%
      \end{center}%
    \end{@twocolumnfalse}%
  ]%
  \thispagestyle{empty}%
}
\makeatother

\setlength{\bibsep}{1.5pt plus 0.5pt}
\renewcommand{\bibfont}{\footnotesize}
