export async function build({presentation, input:d}) {
  const slide = presentation.slides.getItem(0);
  slide.size = {width:1600,height:900};
  slide.background.fill = '#FFFFFF';
  const navy='#123040', ink='#203A49', muted='#5B6D77', gray='#7B8790', rect='#C16A3A', ramp='#008975';
  const font='Hiragino Sans';
  const ids={};
  function text(name,value,x,y,w,h,size=24,color=ink,bold=false,align='left') {
    const s=slide.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
    s.text=value;
    s.text.style={fontFamily:font,fontSize:size,color,bold,alignment:align,verticalAlignment:'middle',insets:0,wrap:'none'};
    ids[name]=s.toSnapshot().aid;
    return s;
  }
  function chart(x,y,w,h,series,{yTitle,yMax,yStep,xTitle='t (µs)',xMax=100,xStep=25}={}){
    return slide.charts.add('scatter',{
      position:{left:x,top:y,width:w,height:h},title:'',titlePlacement:'none',hasLegend:false,
      scatterOptions:{style:'lineWithMarkers'},series,
      xAxis:{min:0,max:xMax,majorUnit:xStep,numberFormatCode:'0',title:{text:xTitle,textStyle:{fontSize:18,typeface:font,fill:muted}},
        textStyle:{fontSize:18,typeface:'Arial',fill:muted},line:{fill:'#9EAAB1',width:1},majorGridlines:null},
      yAxis:{min:0,max:yMax,majorUnit:yStep,numberFormatCode:yMax<2?'0.0':'0',title:{text:yTitle,textStyle:{fontSize:18,typeface:font,fill:muted}},
        textStyle:{fontSize:18,typeface:'Arial',fill:muted},line:{fill:'none',width:0},majorGridlines:{fill:'#E5EAED',width:1}},
      chartFill:'#FFFFFF',chartLine:{fill:'none',width:0},plotAreaFill:'#FFFFFF',plotAreaLine:{fill:'none',width:0}
    });
  }
  const line=(name,x,values,color,marker='none')=>({name,xValues:x,values,fill:color,line:{fill:color,width:3},marker:{symbol:marker,...(marker==='none'?{}:{size:6}),fill:color}});
  text('title','Results and Implications',80,48,1440,72,54,navy,true).text.style={fontFamily:'Arial',fontSize:54,bold:true,color:navy,insets:0,verticalAlignment:'middle'};
  text('takeaway','振幅較正で角度誤差を抑え、パルス整形で残留Infidelityを44.6%低減',80,132,1440,42,28,navy,true);
  text('legend_nominal','● 公称矩形',80,192,200,30,21,gray,true);
  text('legend_rect','■ 振幅較正した矩形',278,192,285,30,21,rect,true);
  text('legend_shaped','▲ 整形＋振幅較正',575,192,270,30,21,ramp,true);
  text('conditions','T = 100 µs、全ノイズON、η = 0.1',1005,192,515,30,21,muted,false,'right');

  text('heading_infidelity','Infidelity',80,244,460,40,30,navy,true);
  chart(70,295,480,244, [
    line('公称矩形',d.nbar,d.series.standard_nominal.infidelity_percent,gray,'circle'),
    line('較正矩形',d.nbar,d.series.standard.infidelity_percent,rect,'square'),
    line('整形＋較正',d.nbar,d.series.smooth_detuning.infidelity_percent,ramp,'triangle')
  ],{yTitle:'1 − Favg (%)',yMax:1.4,yStep:0.4,xTitle:'平均フォノン数 n̄',xMax:4,xStep:1});
  text('infidelity_values','n̄ = 4：1.228% / 0.937% / 0.519%',80,538,480,30,20,ink);

  text('heading_chi','χ行列',600,244,385,40,30,navy,true);
  text('chi_subtitle','較正矩形の Re χerr ×10³、n̄ = 4',600,286,400,29,20,muted);
  const chiValues=[['','II','IX','XI','XX']];
  for(let i=0;i<4;i++) chiValues.push([d.chi_labels[i],...d.chi_rect[i].map((v,j)=>(i===0&&j===0)?'除外':(Math.abs(v)<0.000005?'0':(1000*v).toFixed(2)))]);
  const mat=slide.tables.add({rows:5,columns:5,left:600,top:328,width:392,height:193,columnWidths:[56,84,84,84,84],values:chiValues});
  mat.borders.assign({fill:'#FFFFFF',width:2});
  for(let r=0;r<5;r++) for(let c=0;c<5;c++) {
    const cell=mat.getCell(r,c);
    cell.text.style={fontFamily:font,fontSize:21,color:ink,alignment:'center',verticalAlignment:'middle',insets:0,bold:r===0||c===0};
    if(r===0||c===0) cell.fill='#FFFFFF';
    else if(r===1&&c===1) cell.fill='#F1F4F5';
    else {
      const v=d.chi_rect[r-1][c-1];
      cell.fill=Math.abs(v)<5e-6?'#F7F9FA':v<0?'#CADFEA':v>0.004?'#D98B60':'#F0D6C2';
    }
  }
  text('chi_note','χII,II = 0.9883　　Re χIX,XI ≃ −Re χII,XX',600,530,420,26,18,ink);
  text('chi_imag','Im χII,XX = 4.09×10⁻⁴',600,558,410,23,18,muted);

  text('heading_generator','生成子別の誤差',1050,244,470,40,30,navy,true);
  text('generator_subtitle','K = log R の主要5成分、×10⁻³/gate',1050,286,470,29,20,muted);
  const genTerms=['H:XX','S:XX','S:IX','S:XI','C:IX,XI'];
  const genLabels=['HXX（角度）','SXX','SIX','SXI','CIX,XI（相関）'];
  const genVals=[['成分','較正矩形','整形＋較正'],...genTerms.map((key,i)=>[genLabels[i],(d.generators[key].rectangular*1000).toFixed(3),(d.generators[key].shaped*1000).toFixed(3)])];
  const table=slide.tables.add({rows:6,columns:3,left:1050,top:328,width:470,height:218,columnWidths:[204,133,133],values:genVals});
  table.borders.assign({fill:'#FFFFFF',width:1});
  for(let r=0;r<6;r++) for(let c=0;c<3;c++){
    const cell=table.getCell(r,c);
    cell.text.style={fontFamily:font,fontSize:r===0?20:22,color:c===1?rect:c===2?ramp:ink,bold:r===0||r===2,alignment:c===0?'left':'right',verticalAlignment:'middle',insets:{left:5,right:8,top:2,bottom:2}};
    cell.fill=r===0?'#F0F4F6':r===2?'#F6F8F9':'#FFFFFF';
  }
  text('generator_note','S：確率的成分　C：相関成分（符号付き係数）',1050,554,470,27,18,muted);

  text('heading_drive','駆動強度の構成と較正',80,603,900,40,30,navy,true);
  text('drive_summary','矩形：A*/A₀ = 1.04977　　hXX：7.27×10⁻² から 4.16×10⁻⁴ rad/gate',80,648,920,30,20,ink);
  const t=d.waveform.time_us;
  chart(70,691,437,139,[
    line('較正矩形',t,t.map(()=>d.waveform.rect_amplitude_khz),rect),
    line('整形＋較正',t,d.waveform.amplitude_khz,ramp)
  ],{yTitle:'A / 2π (kHz)',yMax:8,yStep:4});
  chart(535,691,470,139,[
    line('較正矩形',t,t.map(()=>10),rect),
    line('整形＋較正',t,d.waveform.detuning_khz,ramp)
  ],{yTitle:'δ / 2π (kHz)',yMax:1000,yStep:500});
  text('drive_peak','ピーク A/2π：2.62 kHz / 7.09 kHz',80,832,480,25,18,ink);
  text('drive_detuning','整形：離調 50.2–903.2 kHz ＋ 振幅ランプ',550,832,480,25,18,ink);

  text('heading_pulse','パルス整形の結果',1050,603,470,40,30,navy,true);
  text('pulse_baseline','較正済み矩形との比較（n̄ = 4）',1050,648,470,30,21,muted);
  text('pulse_reduction','44.6%',1050,687,230,66,58,ramp,true);
  text('pulse_metric_label','Infidelity 低減',1293,712,227,36,25,ink,true);
  text('pulse_values','0.937% から 0.519%',1050,760,470,32,25,ink);
  text('pulse_correlation','相関成分 CIX,XI は 93.1% 低減',1050,800,470,27,21,ramp,true);
  text('pulse_residual','最大残留成分：SXX = 5.10×10⁻³/gate',1050,833,470,27,20,ink);

  text('scope_note','整形はHughes型。各温度で振幅較正。ピーク駆動は矩形の2.70倍、光散乱率は一定。数値収束の追加検証は未完了。',80,872,1440,22,16,muted);
  slide.speakerNotes.text = `1枚の結果整理。添付1600×900画像の白背景、濃紺の見出し、タイトル位置を踏襲。\n\n`+
  `比較はすべてT=100 µs、η=0.1、全4ノイズ源を公称レートに固定。加熱10 s^-1、運動位相緩和18 s^-1、T2*=0.3 s、Rayleigh3 s^-1、Raman1 s^-1。光散乱率は駆動強度に依存させていない。\n`+
  `Infidelityは100(1-Favg)の百分率。代表値、χ部分行列、生成子表、制御波形、相対低減率はnbar=4。曲線はnbar=0.01,1,2,3,4の保存計算点を接続。\n`+
  `図表には同一の100 µsデータを使用。原稿中の別計算の丸め値（hXX=4.34e-4等）とは混ぜていない。振幅較正は温度ごとに独立で、静的制御の温度ロバスト性を示す曲線ではない。\n`+
  `χはpost-gate誤差チャネル、Trχ=1、E(ρ)=ΣχμνPμρPν。保存QuTiP χをcanonical Pauli基底に換算してCPTP射影した。表示はII,IX,XI,XXの実部の部分行列で、II,IIを色表示から除外。虚部の主要成分は別記。\n`+
  `K=log Rの完全H/S/C/A分解（240係数）から主要5成分を表示。表の値は1000倍した符号付き係数であり、独立の正のLindblad率やinfidelity寄与率ではない。HXX=-i[XX,ρ]、SP=PρP-ρ、CIX,XIは対称交差項。\n`+
  `44.587%は1-0.5189950268/0.9365948252、93.12398%は1-|0.00019216108/0.00279465454|。SXXは0.00519085から0.00510416とほぼ残存。χの交差係数と生成子の交差係数を区別する。\n`+
  `駆動のAは有効側帯結合（角周波数）、先頭のLD因子を吸収済み。Hughes方式のΩg=2A。δは側帯からの離調。矩形A0/(2π)=2.5kHz、δ/(2π)=10kHz。Hughes型の基準225.8 µs波形を2.258倍圧縮、離調と振幅を2.258倍。最小離調は基準で22.245459873 kHz。振幅立上り/下り各2.2143µs、離調掃引各44.28698µs、保持6.99734µs。ピーク7.09026 kHz、矩形2.62443 kHzで比2.70163。\n`+
  `保存結果の波形対には追加のカットオフ・刻み収束検証が必要。未実施の検証を完了扱いにしていない。\n\n出典（プロジェクトルートからのパス）:\n${d.sources.join('\n')}`;
  return {slideId:slide.toSnapshot().aid,ids,slideCount:presentation.slides.items.length};
}
