# Person 5 — Error Analysis, Computational Cost, and Live Demonstration

> Draft status: structure and verified CRNN facts are included. Replace all `[TO BE FILLED]` fields only after running the complete prediction export for every model. Do not report placeholder values as experimental results.

## Error Analysis

The error analysis is performed at the line level by comparing each model prediction with its ground-truth transcription. Character Error Rate (CER) and Word Error Rate (WER) are reported using the same evaluation convention as the project. Character-level edit operations are additionally categorized into substitutions, deletions, and insertions. The analysis should be run on the locked test split and should use identical sample IDs across model families.

The current repository contains aggregate CRNN test metrics, but it does not contain per-sample prediction files. Therefore, examples of specific recognition failures and the full error-operation counts cannot yet be verified.

### Table 6. Error Analysis

| Model | Test CER (%) | Test WER (%) | Substitutions | Deletions | Insertions | Most affected class |
|---|---:|---:|---:|---:|---:|---|
| SimpleCNNBaseline | [TO BE FILLED] | [TO BE FILLED] | [TO BE FILLED] | [TO BE FILLED] | [TO BE FILLED] | [TO BE FILLED] |
| CRNN (BiLSTM-256) | 10.07 ± 0.08 | 32.10 ± 0.39 | [TO BE FILLED] | [TO BE FILLED] | [TO BE FILLED] | [TO BE FILLED] |
| TrOCR (Fine-Tuned) | TBD | TBD | TBD | TBD | TBD | TBD |
| Enhanced Model | TBD | TBD | TBD | TBD | TBD | TBD |

The CRNN test results available for the three seeds show CER values of 10.12%, 10.13%, and 9.95%, and WER values of 32.63%, 31.95%, and 31.71%, respectively. The mean and sample standard deviation are 10.07 ± 0.08% CER and 32.10 ± 0.39% WER.

## Discussion

The available CRNN runs are consistent across the three reported seeds, with a relatively small standard deviation in both CER and WER. The repository's experiment JSON files also provide character-class recall and line-length CER for the CRNN runs. These metrics can guide further investigation, but they should not be interpreted as a complete alignment-based error analysis.

The README reports the SimpleCNN baseline at 26.88 ± 0.53% test CER, 68.80 ± 0.80% test WER, and 1.98 ± 0.08 ms inference latency. The CRNN is reported at 10.07 ± 0.08% test CER, 32.10 ± 0.39% test WER, and approximately 4.04 ± 0.11 ms latency. These values suggest a substantial accuracy improvement for CRNN with higher inference latency. Confirm the baseline source experiment files before treating its summary as independently audited.

## Computational Cost

Computational cost is compared using parameter count, checkpoint size, total training time, per-sample inference latency, hardware, and peak GPU memory when available. Measurements should be collected on the same hardware and with the same batch-size and timing protocol wherever possible.

### Table 7. Computational Cost

| Model | Parameters | Model size (MB) | Training time (sec) | Inference (ms/sample) | Peak GPU memory (MB) |
|---|---:|---:|---:|---:|---:|
| SimpleCNNBaseline | 1,663,824 | 6.36 | 138.80 ± 2.41 | 1.98 ± 0.08 | Not recorded |
| CRNN (BiLSTM-256) | 5,337,296 | 20.38 | 1588.88 ± 15.54 | 4.04 ± 0.11 | Not recorded |
| TrOCR (Fine-Tuned) | TBD | TBD | TBD | TBD | TBD |
| Enhanced Model | TBD | TBD | TBD | TBD | TBD |

The SimpleCNN and CRNN summary values above are transcribed from the repository README. The CRNN timing values are also consistent with the three available CRNN experiment JSON files. Peak GPU memory is not recorded in the supplied experiment files and is therefore marked as unavailable.

## Limitations

- The supplied ZIP does not include trained checkpoint files.
- It does not include per-sample predictions, so detailed error examples cannot yet be substantiated.
- TrOCR and Enhanced Model results are marked TBD in the repository README.
- Peak GPU memory is not recorded in the supplied experiment JSON files.
- The current demo implementation supports the repository's CRNN architecture; additional model families need their own loading and preprocessing adapters.
- Latency comparisons are meaningful only when the hardware, batch size, warm-up, and measurement protocol are controlled.

## Ethics

The IAM handwriting data should be used in accordance with its dataset terms and research conditions. Handwritten text may contain personal or sensitive information; demo users should avoid uploading private documents or personally identifying content. Predictions are automated and may contain errors, so outputs should be reviewed before being used in consequential contexts. The system should be presented as a research prototype, not as a certified transcription service.

## Conclusion

The available project results show that the CRNN substantially improves recognition accuracy over the SimpleCNN baseline in the reported evaluation. This improvement comes with increased model size, training time, and inference latency. A complete comparison across all model families depends on receiving the missing TrOCR and Enhanced Model results and their prediction exports.

## Future Work

Future work includes collecting aligned test predictions for all model families, expanding error analysis by character type and line length, recording peak GPU memory under a standardized protocol, benchmarking all models on identical hardware, and extending the interactive demo with adapters for TrOCR and the enhanced architecture.
