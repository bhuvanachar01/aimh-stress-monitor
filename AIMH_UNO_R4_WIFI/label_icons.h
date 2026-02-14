#ifndef LABEL_ICONS_H
#define LABEL_ICONS_H

#include <Arduino.h>
#include <Arduino_LED_Matrix.h>

// Compact 3x5 uppercase glyphs for: U,S,B,O,K,E,R,N,L,M,H
// Each glyph is [5 rows][3 cols], 1 = LED ON (top-aligned).
// Looks crisp on the UNO R4’s 12×8 matrix.

struct Glyph3x5 { uint8_t r[5][3]; };

// ---- Glyphs (3x5) ----
static const Glyph3x5 G_U = { { {1,0,1}, {1,0,1}, {1,0,1}, {1,0,1}, {0,1,0} } };
static const Glyph3x5 G_S = { { {0,1,1}, {1,0,0}, {0,1,0}, {0,0,1}, {1,1,0} } };
static const Glyph3x5 G_B = { { {1,1,0}, {1,0,1}, {1,1,0}, {1,0,1}, {1,1,0} } };

static const Glyph3x5 G_O = { { {0,1,0}, {1,0,1}, {1,0,1}, {1,0,1}, {0,1,0} } };
static const Glyph3x5 G_K = { { {1,0,1}, {1,1,0}, {1,1,0}, {1,0,1}, {1,0,1} } };

static const Glyph3x5 G_E = { { {1,1,1}, {1,0,0}, {1,1,0}, {1,0,0}, {1,1,1} } };
static const Glyph3x5 G_R = { { {1,1,0}, {1,0,1}, {1,1,0}, {1,1,0}, {1,0,1} } };

static const Glyph3x5 G_N = { { {1,0,1}, {1,1,1}, {1,1,1}, {1,0,1}, {1,0,1} } };
static const Glyph3x5 G_L = { { {1,0,0}, {1,0,0}, {1,0,0}, {1,0,0}, {1,1,1} } };
static const Glyph3x5 G_M = { { {1,1,1}, {1,0,1}, {1,0,1}, {1,0,1}, {1,0,1} } };
static const Glyph3x5 G_H = { { {1,0,1}, {1,0,1}, {1,1,1}, {1,0,1}, {1,0,1} } };

// Lookup by letter
static inline const Glyph3x5* glyphForChar(char c){
  switch(c){
    case 'U': return &G_U;
    case 'S': return &G_S;
    case 'B': return &G_B;
    case 'O': return &G_O;
    case 'K': return &G_K;
    case 'E': return &G_E;
    case 'R': return &G_R;
    case 'N': return &G_N;
    case 'L': return &G_L;
    case 'M': return &G_M;
    case 'H': return &G_H;
    default:  return nullptr;
  }
}

// Render short labels (USB, S, OK, ER, N/L/M/H) centered on 12×8 panel.
static inline void labelIconsShow(ArduinoLEDMatrix& matrix, const char* text){
  uint8_t frame[8][12];
  for(int r=0;r<8;++r) for(int c=0;c<12;++c) frame[r][c]=0;

  // Uppercase + length cap
  char buf[6]; // max 5 letters + '\0'
  int len = 0;
  for(; len<5 && text[len]; ++len){
    char ch = text[len];
    if(ch>='a' && ch<='z') ch = ch - 'a' + 'A';
    buf[len] = ch;
  }
  buf[len] = '\0';
  if(len==0){ matrix.renderBitmap(frame,8,12); return; }

  // total width for 3x5 glyphs with 1 px spacing
  const int glyphW = 3;
  const int glyphH = 5;
  int total = glyphW*len + ((len>1)?(len-1):0);

  // Centering
  const int top = (8 - glyphH)/2;     // =1
  const int startX = (12 - total)/2;  // centered

  int x = startX;
  for(int i=0;i<len; ++i){
    const Glyph3x5* g = glyphForChar(buf[i]);
    if(g){
      for(int rr=0; rr<glyphH; ++rr){
        for(int cc=0; cc<glyphW; ++cc){
          int xc = x + cc;
          int yr = top + rr;
          if(xc>=0 && xc<12 && yr>=0 && yr<8){
            frame[yr][xc] = g->r[rr][cc] ? 1 : 0;
          }
        }
      }
      x += glyphW;
      if(i+1<len) x += 1; // 1 px spacing
    } else {
      x += glyphW + 1; // unknown char = blank space
    }
  }

  matrix.renderBitmap(frame, 8, 12);
}

#endif
