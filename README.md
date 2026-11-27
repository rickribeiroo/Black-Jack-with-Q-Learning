# Black Jack with Q-Learning

Implementação do algoritmo **Q-Learning** para o jogo **Blackjack (21)** em **Python** (biblioteca padrão) e **HTML/CSS/JS**, reproduzindo o modelo de **Rodrigues Jr e Ottoni (2020)** com 18 estados (`4` a `21`), 2 ações (`Comprar` e `Parar`) e visualização da matriz $Q$ em tempo real.

## Requisitos

- Python 3.10+ (sem dependências externas)

## Como executar

```bash
python server.py
```

Depois, abra no navegador:

```text
http://127.0.0.1:8000
```

## Testes

```bash
python -m unittest discover -s tests -v
```

## Estrutura do projeto

- `blackjack_env.py` — Regras do baralho de 52 cartas, Ás dinâmico, recompensas e turno do dealer.
- `q_learning.py` — Agente Q-Learning ($18 \times 2$), presets do artigo e simulação de épocas.
- `server.py` — Servidor HTTP e API JSON usando `http.server`.
- `static/` — Interface web (`index.html`, `styles.css`, `app.js`).
- `tests/` — Testes unitários (`test_rl_blackjack.py`).

## Referência

RODRIGUES JUNIOR, H. M.; OTTONI, A. L. C. *Aplicação do Aprendizado por Reforço no Blackjack: Estudo de Caso de Estimação de Parâmetros*. Anais da SBA, 2020.
