  function fitness = tryKapur(image_hist_p, no_level, k)      
      
       omega = zeros (1, no_level + 1); %概率
       H   = zeros (1, no_level + 1); %Kapur熵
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
        

           omega(level_indx) = sum(image_hist_p(start_pos:end_pos));%某一小部分的概率ΣPi

            
           for i = start_pos: end_pos %某一小部分的Kapur熵
               if image_hist_p(i)>0
               H(level_indx) = H(level_indx) + (-(image_hist_p(i)./omega(level_indx)).*log((image_hist_p(i)./omega(level_indx))));
               end
           end
           %如果图片在某以范围灰度值内没有像素点（一般是很大一个数~256）
           %则将这部分去除
           if omega(level_indx)==0
              H(level_indx)=0; 
           end
       end
    
        % 计算类间方差（各部分累加和）     
        entropies = 0;
    
        % This is the calculation of between class variance 类间方差计算
        for i=1:(no_level+1)
            entropies = entropies + H(i);
        end
    
        fitness = entropies;
    end