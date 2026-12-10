# Roteiro — demo `demo_imagens.livemd`

Duração alvo: **8–10 min**. Mensagem central: o nx_py faz um tensor Nx
**atravessar para o Python como um valor qualquer** e, quando o tensor está no
EXLA, os dois lados usam **a mesma memória**. O foco é interoperabilidade,
ergonomia e memória, não velocidade.

## Antes da banca

- [ ] Abrir o Livebook e o notebook com antecedência.
- [ ] Rodar **Evaluate all** uma vez (o primeiro `Mix.install` compila o EXLA e
      baixa o scikit-image; pode levar minutos). Na apresentação, as células
      já estarão avaliadas ou rodarão rápido pelo cache.
- [ ] Deixar o seletor da Parte 1 em **Detecção de bordas** (o efeito mais
      visível).
- [ ] Zoom do navegador em ~125% para a sala enxergar o código.
- [ ] Plano B: screenshots de cada parte, caso algo trave.

---

## 0. Abertura (≈1 min) — setup e "Onde o nx_py aparece"

**Mostrar:** a célula do `Mix.install` e o diagrama.

**Falar:**
- "Python tem o ecossistema de bibliotecas (aqui, o scikit-image). Elixir não
  tem algo equivalente para imagens."
- "`NxPy.init_python` prepara o Python embutido com NumPy, o pacote do nx_py
  e o que eu pedir; aqui, o scikit-image."
- Apontar o diagrama: "a imagem sai do Elixir, é processada no Python e volta.
  As duas setas são o nx_py."
- Passar rápido pela tabela: "essas são as quatro peças que vão aparecer."

## 1. Preparação (≈30 s)

**Mostrar:** a imagem sintética.

**Falar:**
- "Para o computador, uma imagem colorida é só um tensor `u8` com forma
  `{altura, largura, 3}`."
- "Gerei a imagem no próprio Elixir, com Nx: um gradiente e um círculo. Não
  dependo de arquivo nenhum."

## 2. Parte 1 — Elixir usando o scikit-image (≈2–3 min)

**Objetivo:** mostrar **ergonomia**: o tensor entra e sai do Python sem
conversão manual.

**Mostrar:** o seletor e a célula do `Pythonx.eval`.

**Falar, apontando os comentários `# nx_py` no código:**
1. "Eu passo o tensor `imagem` no mapa de variáveis, **como passaria um número
   ou uma string**."
2. "No Python, `img.array` já é um array NumPy com o tipo e a forma certos.
   Não precisei dizer nada sobre `uint8` ou `320 × 480 × 3`."
3. "O scikit-image faz o trabalho. No fim, embrulho o resultado em
   `NxTensor`."
4. "De volta ao Elixir, `NxPy.from_python` transforma em tensor Nx de novo."

**Ação ao vivo (opcional):** trocar o seletor para **Efeito cartoon** e
reavaliar a célula do `Pythonx.eval` (lembrar: trocar o seletor não reavalia
sozinho).

**Se perguntarem por que `BinaryBackend` aqui:** "nesta parte o foco é a
facilidade de uso. O resultado é uma imagem nova criada pelo Python; voltar
como cópia deixa o tensor independente do objeto Python. O zero-copy é o
assunto da próxima parte."

### E se não existisse o nx_py? (≈30 s)

**Mostrar:** a mensagem de erro.

**Falar:**
- "Sem o nx_py, o Pythonx simplesmente não sabe o que é um tensor Nx."
- "A alternativa seria converter à mão: transformar em *bytes*, repetir o
  tipo e a forma do lado Python e fazer tudo de novo na volta. É fácil errar
  e é código repetido em todo projeto. O nx_py encapsula isso."

## 3. Parte 2 — A mesma memória em dois mundos (≈2–3 min)

**Objetivo:** mostrar o **compartilhamento de memória** (zero-copy).

**Mostrar:** a célula `pintar_moldura`.

**Falar:**
- "Agora o Python **desenha uma moldura vermelha** na imagem e **não devolve
  nada**. A pergunta é: o tensor do Elixir muda?"
- "O código Python é o mesmo nos dois casos; só muda onde o tensor está
  guardado, o *backend*."

### Sem cópia (EXLA)

**Mostrar:** antes/depois e a tabela de endereços.

**Falar:**
- "O tensor está no EXLA, cujos dados ficam num *buffer* nativo, fora da
  BEAM. O nx_py passa para o Python **um ponteiro** para esse *buffer*, e o
  NumPy cria uma *view* sobre ele."
- Apontar a imagem: "nenhuma linha de Elixir mexeu em `img_exla`, e ela
  ganhou a moldura."
- Apontar a tabela: "o endereço visto pelo Elixir e pelo Python é **o
  mesmo**. Não houve cópia na ida nem na volta."

### Com cópia (`BinaryBackend`)

**Mostrar:** a imagem sem moldura.

**Falar:**
- "O `BinaryBackend`, padrão do Nx, guarda os dados num binário da BEAM, que é
  imutável. O nx_py então entrega uma **cópia** ao Python: ele desenha na
  cópia, e o tensor do Elixir não muda."
- Fechamento: "a chamada é a mesma; quem escolhe entre segurança (cópia) e
  economia de memória (sem cópia) é o usuário."

**Ressalva honesta (dizer em uma frase):** "o preço do zero-copy é cuidar do
ciclo de vida: o tensor original precisa continuar vivo enquanto o Python usa
a memória."

## 4. Parte 3 — O ganho em memória (≈1–2 min)

**Objetivo:** dar um número para a diferença de memória.

**Mostrar:** a tabela com as barras.

**Falar:**
- "Aqui não uso a imagem: ela tem ~450 KB, abaixo do ruído da medição. Uso um
  tensor de **256 MB**."
- "Meço o RSS, a memória física do processo inteiro (BEAM, EXLA e Python),
  antes e depois de enviar o tensor com `NxPy.to_python`."
- "Com cópia, a memória cresce na ordem do tamanho do tensor; sem cópia, fica
  perto de zero."
- "O valor com cópia varia entre execuções porque o alocador reaproveita
  memória; a medição rigorosa, com repetições, está na Seção 3.8 do
  documento."

**Se perguntarem sobre a volta:** "com cópia, a volta copia de novo; cada
travessia duplica o dado. Com EXLA, a volta também é por ponteiro: os três,
original, array NumPy e tensor reconstruído, apontam para o mesmo
endereço."

## 5. Fechamento (≈30 s)

- "O nx_py faz o tensor Nx atravessar para o Python como um valor qualquer,
  nos dois sentidos."
- "Com EXLA, Elixir e Python trabalham **na mesma memória**, sem cópia."
- "Isso deixa usar o ecossistema Python a partir de uma aplicação Elixir sem
  abrir mão das propriedades da BEAM."

---

## Perguntas prováveis

| Pergunta | Resposta curta |
|---|---|
| O que é o EXLA? | *Backend* e compilador do Nx baseado no XLA (Google). Os dados ficam num *buffer* nativo (RAM com `client: :host`, ou GPU), fora da BEAM. |
| Por que o `BinaryBackend` não pode ser zero-copy? | Os dados são um binário da BEAM, imutável e gerenciado pela VM; o Python não pode escrever nele. |
| E GPU? | Fora do escopo: o NumPy não tem memória de dispositivo. Está nos trabalhos futuros (CUDA IPC/DLPack). |
| E se o tensor for coletado enquanto o Python usa? | O Python leria memória liberada. Por isso o tensor original precisa ser referenciado até o fim do uso (documentado em `NxPy.from_python/2`). |
| Faz sentido ir com `BinaryBackend` e voltar com EXLA? | Funciona, mas paga a cópia na ida e herda o risco do zero-copy na volta. Só faz sentido quando o dado nasce no Python. |
| É mais rápido? | Não é o foco. O ganho é de interoperabilidade e memória; evitar cópia também evita tempo, mas não medi desempenho. |
