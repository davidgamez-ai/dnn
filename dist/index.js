import { MNISTTester } from "./MNISTTester.js";
import { XORTester } from "./XORTester.js";
// learningRate 0.01, epochs 2000, randomSeed 9; change any of them here.
const hyperparameters = XORTester.defaultHyperparameters();
const xorTester = new XORTester(hyperparameters);
xorTester.run();
// To run the digits network instead:
const mnistHyperparameters = MNISTTester.defaultHyperparameters();
const mnistTester = new MNISTTester(mnistHyperparameters);
mnistTester.run();
//# sourceMappingURL=index.js.map