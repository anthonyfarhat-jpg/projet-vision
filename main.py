import torch
from model import CNN
from segmentation import segment_image
from predict import predict_symbol
from parser import merge_digits
from solver import solve_expression

# classes MUST match training order
classes = ['0','1','2','3','4','5','6','7','8','9','+','-','x','=','/']

# load model
model = CNN(num_classes=len(classes))
model.load_state_dict(torch.load("best_model.pth"))
model.eval()

# 1. segmentation
symbols_img = segment_image("test.png")

# 2. prediction
symbols = []
for roi in symbols_img:
    s = predict_symbol(model, roi, classes)
    symbols.append(s)

print("Raw symbols:", symbols)

# 3. merge digits
symbols = merge_digits(symbols)

# 4. expression
expression = ''.join(symbols)
print("Expression:", expression)

# 5. solve
result = solve_expression(expression)
print("Result:", result)