function [I1,name] = get_image(A)
switch A
    case 1 
        I1 = imread('..\img\1.jpg');
        name = '1';
    case 2 
        I1 = imread('..\img\2.jpg');
        name = '2';
    case 3 
        I1 = imread('..\img\3.jpg');
        name = '3';
    case 4 
        I1 = imread('..\img\4.jpg');
        name = '4';
    case 5 
        I1 = imread('..\img\5.jpg');
        name = '5';
    case 6 
        I1 = imread('..\img\6.jpg');
        name = '6';
    case 7 
        I1 = imread('..\img\7.jpg');
        name = '7';
    case 8 
        I1 = imread('..\img\8.jpg');
        name = '8';
    case 9 
        I1 = imread('..\img\9.jpg');
        name = '9';
    case 10 
        I1 = imread('..\img\10.jpg');
        name = '10';
    case 11 %nci9数据集               NO
        I1 = imread('..\img\11.jpg');
        name = '11';
    case 12 %Colon数据集
        I1 = imread('..\img\12.jpg');
        name = '12';
    case 13 %ALLAML.mat数据集
        load ./Dataset/ALLAML.mat;
        name = 'ALLAML';
    case 14 %GLI-85数据集
        load ./Dataset/GLI-85.mat;
        name = 'GLI-85';
    case 15 %orlraws10P
        load ./Dataset/orlraws10P.mat;
        name = 'orlraws10P';
    case 16 %pixraw10P.mat
        load ./Dataset/pixraw10P.mat;
        name = 'pixraw10P';
    case 17 %BASEHOCK.mat
        load ./Dataset/BASEHOCK.mat;
        name = 'BASEHOCK';

end






end
