# Coin Count Application (Planned)

Future vertical app plugging into `coverslip.core.ModelRegistry` without modifying the
shared FastAPI serving layer, PostgreSQL/SQL analytics, or Docker/CI pipeline.

## Planned Scope
- **Input**: Tabletop photo of US coins (Penny / Nickel / Dime / Quarter).
- **Model**: Multi-head PyTorch U-Net (foreground mask + per-coin center distance map for
  touching coins + denomination classification head).
- **Output**: Total coin count, per-denomination breakdown, estimated USD value, and
  interactive visual overlay (also exportable to ONNX for Web and Core ML for iOS).
