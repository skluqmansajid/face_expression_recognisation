import fer, inspect
print("fer.__file__:", getattr(fer,'__file__',None))
print("fer.__version__:", getattr(fer,'__version__',None))
print("public names:",[n for n in dir(fer) if not n.startswith('_')])
for name in ['FER','Detector','FERDetector','EmotionDetector','FERFaceDetector','FaceDetector']:
    print(name, 'in module?', hasattr(fer, name))
