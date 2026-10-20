import { Hyperparameters } from "./Hyperparameters.js";
import { MNISTNetwork } from "./MNISTNetwork.js";
import { MNISTTrainer } from "./MNISTTrainer.js";
import { MNISTTester } from "./MNISTTester.js";
import { XORTester } from "./XORTester.js";

// learningRate 0.01, epochs 2000, randomSeed 9; change any of them here.
const hyperparameters: Hyperparameters = XORTester.defaultHyperparameters();

const xorTester = new XORTester(hyperparameters);
xorTester.run();

// To run the digits network instead:
const mnistHyperparameters: Hyperparameters = MNISTTester.defaultHyperparameters();

const mnistTester = new MNISTTester(mnistHyperparameters);
mnistTester.run();


