%Otsu方法核心 输入参数为 每个像素概率、阈值个数、粒子位置矩阵、整幅图像平均灰度值
%更重要的是解决了某一部分无像素点使得类间方差值为NAN的问题
function fitness = tryOtsu(image_hist_p, no_level, k, mau_t)

    %% 阈值有一端为1的特殊情况 如【1,56,137】
    
     % 计算以各个阈值为边界的部分的概率和平均灰度
     % For number levels 数量级
     % ※※※如何设置 体现出k1、k2、kn.....※※※
     % 这也是为什么要把位置x排序的原因
    if k(1)==1
        % Zero'th and First'th order moment 零阶矩与一阶矩定义
        omega = zeros (1, no_level); %概率
        mau   = zeros (1, no_level); %平均灰度
        for level_indx = 1:no_level
           if level_indx == 1
               start_pos = 1;
               end_pos   = k(level_indx+1);
           elseif ((level_indx > 1) && (level_indx < no_level))
               start_pos = k(level_indx)+1;
               end_pos   = k(level_indx+1);
           else
               start_pos = k(level_indx)+1;
               end_pos   = 256;    
           end
           % Calculation of zeroth and first order moment 零阶矩与一阶矩计算
           omega(level_indx) = sum(image_hist_p(start_pos:end_pos));%某一小部分的概率ΣPi
            
           for i = start_pos: end_pos %某一小部分的平均灰度
               mau(level_indx) = mau(level_indx) + (i*image_hist_p(i)...
                                                    /omega(level_indx));
           end
           %如果图片在某以范围灰度值内没有像素点（一般是很大一个数~256）
           %则将这部分去除
           if omega(level_indx)==0
              mau(level_indx)=0; 
           end
        end
        
        % 计算类间方差（各部分累加和）     
        sigma_b_sqr = 0;
    
        % This is the calculation of between class variance 类间方差计算
        for i=1:no_level
            sigma_b_sqr = sigma_b_sqr + (omega(i).*((mau(i)-mau_t).^2));
        end
    
        fitness = sigma_b_sqr;
        
    %% 阈值有一端为256的特殊情况 如【2,56,256】    
    elseif k(no_level)==256
           % Zero'th and First'th order moment 零阶矩与一阶矩定义
        omega = zeros (1, no_level); %概率
        mau   = zeros (1, no_level); %平均灰度
        for level_indx = 1:no_level
           if level_indx == 1
               start_pos = 1;
               end_pos   = k(level_indx);
           elseif ((level_indx > 1) && (level_indx < no_level))
               start_pos = k(level_indx-1)+1;
               end_pos   = k(level_indx);
           else
               start_pos = k(level_indx-1)+1;
               end_pos   = 256;    
           end
           % Calculation of zeroth and first order moment 零阶矩与一阶矩计算
           omega(level_indx) = sum(image_hist_p(start_pos:end_pos));%某一小部分的概率ΣPi
            
           for i = start_pos: end_pos %某一小部分的平均灰度
               mau(level_indx) = mau(level_indx) + (i*image_hist_p(i)...
                                                    /omega(level_indx));
           end
           %如果图片在某以范围灰度值内没有像素点（一般是很大一个数~256）
           %则将这部分去除
           if omega(level_indx)==0
              mau(level_indx)=0; 
           end
        end
        
        % 计算类间方差（各部分累加和）     
        sigma_b_sqr = 0;
    
        % This is the calculation of between class variance 类间方差计算
        for i=1:no_level
            sigma_b_sqr = sigma_b_sqr + (omega(i).*((mau(i)-mau_t).^2));
        end
    
        fitness= sigma_b_sqr;
     
    %% 阈值两端都特殊的情况 如【1,56,256】
    elseif   (k(1)==1)&&(k(no_level)==256)
        % Zero'th and First'th order moment 零阶矩与一阶矩定义
        omega = zeros (1, no_level-1); %概率
        mau   = zeros (1, no_level-1); %平均灰度
        for level_indx = 1:(no_level-1)
           if level_indx == 1
               start_pos = 1;
               end_pos   = k(level_indx+1);
           elseif ((level_indx > 1) && (level_indx < (no_level-1)))
               start_pos = k(level_indx)+1;
               end_pos   = k(level_indx+1);
           else
               start_pos = k(level_indx)+1;
               end_pos   = 256;    
           end
           % Calculation of zeroth and first order moment 零阶矩与一阶矩计算
           omega(level_indx) = sum(image_hist_p(start_pos:end_pos));%某一小部分的概率ΣPi
            
           for i = start_pos: end_pos %某一小部分的平均灰度
               mau(level_indx) = mau(level_indx) + (i*image_hist_p(i)...
                                                    /omega(level_indx));
           end
           %如果图片在某以范围灰度值内没有像素点（一般是很大一个数~256）
           %则将这部分去除
           if omega(level_indx)==0
              mau(level_indx)=0; 
           end
        end
        
        % 计算类间方差（各部分累加和）     
        sigma_b_sqr = 0;
    
        % This is the calculation of between class variance 类间方差计算
        for i=1:(no_level-1)
            sigma_b_sqr = sigma_b_sqr + (omega(i).*((mau(i)-mau_t).^2));
        end
    
        fitness = sigma_b_sqr;
        
    %% 其他正常情况 如【2,56,255】
    else
        % Zero'th and First'th order moment 零阶矩与一阶矩定义
       omega = zeros (1, no_level + 1); %概率
       mau   = zeros (1, no_level + 1); %平均灰度
       for level_indx = 1:(no_level+1)
           if level_indx == 1
               start_pos = 1;
               end_pos   = k(level_indx);
           elseif ((level_indx > 1) && (level_indx < (no_level+1)))
               start_pos = k(level_indx-1)+1;
               end_pos   = k(level_indx);
           else
               start_pos = k(level_indx-1)+1;
               end_pos   = 256;    
           end
        
           % Calculation of zeroth and first order moment 零阶矩与一阶矩计算
           omega(level_indx) = sum(image_hist_p(start_pos:end_pos));%某一小部分的概率ΣPi

            
           for i = start_pos: end_pos %某一小部分的平均灰度
               mau(level_indx) = mau(level_indx) + (i*image_hist_p(i)...
                                                    /omega(level_indx));
           end
           %如果图片在某以范围灰度值内没有像素点（一般是很大一个数~256）
           %则将这部分去除
           if omega(level_indx)==0
              mau(level_indx)=0; 
           end
       end
    
        % 计算类间方差（各部分累加和）     
        sigma_b_sqr = 0;
    
        % This is the calculation of between class variance 类间方差计算
        for i=1:(no_level+1)
            sigma_b_sqr = sigma_b_sqr + (omega(i).*((mau(i)-mau_t).^2));
        end
    
        fitness = sigma_b_sqr;
    end
end