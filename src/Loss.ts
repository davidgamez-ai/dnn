/**
 * Cross-entropy loss for one example: -log of the probability the network
 * gave to the correct digit. It is 0 when the network is certain and right,
 * and grows without limit as the correct digit's probability approaches 0.
 * A network guessing evenly across 10 digits scores -log(0.1), about 2.30.
 *
 * @param probabilities The network's output, one probability per digit.
 * @param digit The correct digit (the label).
 */
export function crossEntropyLoss(probabilities: readonly number[], digit: number): number {
    const probability = probabilities[digit];
    if (probability === undefined) {
        throw new RangeError(`Label ${digit} has no matching output; the network has ${probabilities.length} outputs`);
    }
    // A probability of exactly 0 would give -log(0) = Infinity, so use a tiny minimum.
    return -Math.log(Math.max(probability, 1e-12));
}

/**
 * Creates a one-hot vector: 1 at the position of the given digit and 0
 * everywhere else, e.g. oneHot(3, 10) is [0, 0, 0, 1, 0, 0, 0, 0, 0, 0].
 * This is the network's desired output for an image of that digit.
 *
 * @param digit The correct digit (the label).
 * @param length The number of classes.
 */
export function oneHot(digit: number, length: number): number[] {
    const vector = new Array<number>(length).fill(0);
    vector[digit] = 1;
    return vector;
}
