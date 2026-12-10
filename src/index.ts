import { Hyperparameters } from "./Hyperparameters.js";
import { MNISTNetwork } from "./MNISTNetwork.js";
import { MNISTTrainer } from "./MNISTTrainer.js";
import { MNISTTester } from "./MNISTTester.js";
import { XORTester } from "./XORTester.js";

// Both networks run, the XOR network first. To run only one, comment out
// the other's lines.

// XOR network. learningRate 0.01, epochs 2000, randomSeed 9; change any of them here.
const hyperparameters: Hyperparameters = XORTester.defaultHyperparameters();

const xorTester = new XORTester(hyperparameters);
xorTester.run();

// Digits network. epochs 20; everything else takes the Hyperparameters defaults.
const mnistHyperparameters: Hyperparameters = MNISTTester.defaultHyperparameters();

const mnistTester = new MNISTTester(mnistHyperparameters);
mnistTester.run();


