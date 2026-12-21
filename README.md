# NeuronLab

![Stars](https://img.shields.io/github/stars/Akash-bu/NeuronLab?style=for-the-badge)
![Forks](https://img.shields.io/github/forks/Akash-bu/NeuronLab?style=for-the-badge)
![Downloads](https://img.shields.io/github/downloads/Akash-bu/NeuronLab/total?style=for-the-badge)
![Issues](https://img.shields.io/github/issues/Akash-bu/NeuronLab?style=for-the-badge)
![Last Commit](https://img.shields.io/github/last-commit/Akash-bu/NeuronLab?style=for-the-badge)

An interactive neural network simulator built with React, TypeScript, Tailwind CSS, SVG, Framer Motion, KaTeX and Recharts. The entire model runs in the browser. The app uses locally bundled fonts and needs no backend, API keys or external datasets.

[Open the interactive simulator](https://akash-bu.github.io/NeuronLab/)

## Screenshots

![NeuronLab at epoch 24 with the first hidden neuron selected, its activation curve, and live charts for loss, prediction, and gradients](docs/screenshots/overview.png)

<details>
<summary>Explore one training iteration, a single gradient path, and matrix mode</summary>

Select any screenshot to view it at full size.

| 1. Forward pass | 2. Loss calculation |
| --- | --- |
| [![The first input contributes −0.2293 to the running sum of a hidden neuron](docs/screenshots/forward-pass.png)](docs/screenshots/forward-pass.png) | [![Binary cross-entropy compares a prediction of 0.4437 with a target of 1](docs/screenshots/loss.png)](docs/screenshots/loss.png) |
| **3. Backpropagation** | **4. Parameter update** |
| [![Orange connections show how gradients from downstream neurons add up](docs/screenshots/backpropagation.png)](docs/screenshots/backpropagation.png) | [![The inspector applies gradient descent to the first hidden neuron's bias](docs/screenshots/parameter-update.png)](docs/screenshots/parameter-update.png) |
| **Trace a gradient path** | **Inspect the weight matrix** |
| [![A highlighted path connects the output to input x through both hidden layers](docs/screenshots/gradient-path.png)](docs/screenshots/gradient-path.png) | [![Matrix mode highlights the weight row and bias for the selected neuron](docs/screenshots/matrix-mode.png)](docs/screenshots/matrix-mode.png) |

</details>

## Run locally

Use Node.js 22.12+ or 24 and npm. The development server defaults to http://localhost:5173.

```sh
npm ci
npm run dev
```

| Command | Purpose |
| --- | --- |
| `npm test` | Run the engine and replay tests in Vitest |
| `npm run test:ui` | Run Playwright in installed Google Chrome and take screenshots under `test-results/` |
| `npm run build` | Type-check the app and tests, then build static assets in `dist/` |
| `npm run preview` | Serve the production build locally |
| `npm run format` | Format source files, tests and configuration |

## GitHub Pages

The [NeuronLab simulator](https://akash-bu.github.io/NeuronLab/) is built for the `/NeuronLab/` project path. In **Settings → Pages**, select **GitHub Actions** as the publishing source. Each push to `main` runs the tests and builds the app before deploying `dist/`. You can also run the deployment manually from the **Actions** tab.

To preview the Pages build locally, run `npm run build -- --base=/NeuronLab/` followed by `npm run preview -- --base=/NeuronLab/`.

## First experiment

1. The opening view is paused after 24 real gradient descent updates from a seeded 3 → 4 → 3 → 1 network. Reset returns to epoch zero.
2. Select **Forward pass** to watch the weighted sums form. Pause and move the step slider to inspect any calculation. Click a line for its weight, contribution, gradient, and parameter history. The inspector pencil edits parameters.
3. Choose **Loss** and **Backward pass**. The orange signal carries gradients toward the inputs. A magenta signal marks a weight derivative. **Trace gradient path** isolates one term of the chain rule. Click one neuron per layer to change the path.
4. Choose **Update**. The model calculates every gradient from one frozen network. The display reveals the parameter changes one by one, then recomputes the activations. The comparison reports either an increase or a decrease in loss.
5. For a dataset experiment, select XOR or 3-bit parity from the default architecture. Try a learning rate of 0.5 and 1,000 epochs. Train uses all examples for each update. The numbered sample buttons switch the calculation and prediction views while preserving the history. XOR fixes the third input at zero.

**Play** runs through the end of one iteration or resumes a paused operation. **Train** adds the configured number of epochs. Its menu also offers a single epoch or continuous training until stopped. Editing inputs, architecture, a parameter, loss or learning rate starts a new history. Switching datasets reloads the current experiment's initial parameters. Reloading the page restores the seeded example.

## Controls

| Gesture | Action |
| --- | --- |
| Space | Play or pause |
| Left and right arrows | Previous or next operation, including across epochs |
| R | Reset the current experiment |
| F or Escape | Toggle or leave the expanded visualization |
| Drag empty space and scroll | Pan and zoom |
| Double-click the canvas | Fit the network |
| Eye menu | Toggle values, gradient overlays and equations |

The layout supports up to five hidden layers with up to eight neurons each. On small screens, use the side panel buttons and swipe horizontally through the charts. The hidden layers can also be removed to inspect a single output neuron.

## Calculation conventions

- `src/engine.ts` stores each weight matrix as destination rows and source columns. Forward propagation applies the bias before the activation. Inputs receive gradients and stay fixed during training.
- Binary cross-entropy uses a sigmoid output. The implementation uses a stable softplus expression on the logit and simplifies the output delta to prediction minus target. Selecting another output activation switches to squared error. ReLU uses derivative zero at the origin.
- `src/simulation.ts` records epoch snapshots and reconstructs operation state deterministically. Histories stay in memory for the session. Long continuous runs use more memory. Trend charts sample long histories and retain the latest value.
- The loss curve and update use batch means. The inspector shows the selected example's gradients and the mean update for a parameter. The gradient bars are Euclidean norms of each layer's mean weight and bias gradients. Values below 10⁻⁶ and above 100 flag possible vanishing and exploding gradients. A small gradient can also indicate convergence.
- **Check gradients** in Configuration compares every analytic parameter gradient with central differences using a step of 10⁻⁵. A maximum absolute error below 10⁻⁶ passes. ReLU kinks and very large values can affect this diagnostic. Rounding is for display only.
