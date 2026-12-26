# -*- coding: utf-8 -*-

import os 
from ImageConverter import ImageConverter

if __name__ == "__main__":
    # zdjecie którego statystyki chcemy naladować
    trg_img = ""
    
    # zdjęcie do przetworzenia
    src_img = ""
    
    # inicjujemy klasę ze zdjeciem do konwersji
    IC = ImageConverter(src_img, os.getcwd())
    
    # mierzymy docelowe wartosci
    IC.meassure_trg_img(trg_img)
    
    print(f"""
          Docelowe wartoci:
              - blur: {IC.blur_lvl_trg}
              - noise: {IC.noise_lvl_trg}
              - contrast: {IC.contrast_lvl_trg}""")
              
    # wyzwalamy algoytm wyszukujący najlepszą kombinację parametrów konwersji
    # ustalamy liczbę iteracji na 45 i earlly stopping jeli wartoć błędu będzie poniżej 0.4
    IC.find_convertion_values(45, 0.4)
    
    # konwertujemy obraz
    IC.convert_image()
    
    # wywietlamy porównanie
    IC.compare_convertion_side_by_side()

    # ewentualnie zapisujemy wynik, lub przypisujemy rezultat do zmiennej
    conv_img, transform = IC.save(
        out_dir)



for root, dirs, files in os.walk(r'C:\Users\pzu\OneDrive - SpyroSoft S.A\01_Projekty\06_RebalanceEarth\03_DataProcessing\processed_tiles'):
    if 'RoFRS_CC01_4band' in root:
        cnt = 0
        for file in files:           
            if file.endswith('.gpkg'):
                cnt += 1
        
        if cnt != 9:
            print(f'Check: {root}')
                