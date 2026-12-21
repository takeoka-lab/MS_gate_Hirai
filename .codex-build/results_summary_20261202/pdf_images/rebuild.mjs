export async function rebuild({presentation,input:assets}) {
  const s=presentation.slides.getItem(0);
  const inspected=await presentation.inspect({kind:'textbox,chart,table,image',maxChars:100000});
  const objects=inspected.ndjson.trim().split('\n').filter(Boolean).map(JSON.parse);
  const remove=objects.filter(o=>o.slideIndex===0&&o.name!=='title').map(o=>o.id);
  presentation.delete(remove);
  s.size={width:1600,height:900};
  s.background.fill='#FFFFFF';
  const heading=(name,value,x,y,w)=>{
    const t=s.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width:w,height:40},fill:'none',line:{fill:'none',width:0}});
    t.text=value;
    t.text.style={fontSize:28,typeface:'Arial',bold:true,color:'#123040',insets:0,verticalAlignment:'middle',wrap:'none'};
    return t;
  };
  const pic=(name,x,y,height)=>{
    const a=assets[name];
    const width=height*a.width/a.height;
    const img=s.images.add({path:a.path,alt:`既存PDFの図：${a.source}${a.crop_box?'（軸と凡例を保持したパネル抜粋）':''}`,fit:'contain',position:{left:x,top:y,width,height}});
    return {id:img.toSnapshot().aid,width,height};
  };
  heading('pdf_heading_infidelity','Infidelity',80,152,440);
  heading('pdf_heading_chi','χ行列',595,152,400);
  heading('pdf_heading_generator','生成子別のエラー要素',1050,152,470);
  const images={};
  images.infidelity=pic('infidelity',80,204,285);
  images.chi_real=pic('chi_real',610,198,295);
  images.generator=pic('generator',1045,204,283);
  heading('pdf_heading_drive','駆動強度と離調の構成',80,517,590);
  heading('pdf_heading_pulse','パルス整形の結果',740,517,780);
  images.drive_rect=pic('drive_rect',80,563,292);
  images.drive_hughes=pic('drive_hughes',331,563,292);
  images.pulse_infidelity=pic('pulse_infidelity',740,566,285);
  const note=heading('pdf_scope','T = 100 µs。χ行列・制御波形は較正後、n̄ = 4。χII,IIは表示上除外。ピーク駆動は波形ごとに異なり、光散乱率は一定。',80,866,1440);
  note.position={left:80,top:866,width:1440,height:26};
  note.text.style={fontSize:17,bold:false,color:'#5B6D77',insets:0,verticalAlignment:'middle',wrap:'none'};
  s.speakerNotes.text=`既存の出力PDFを高解像度で画像として配置した1枚。図の数値・線・軸・凡例は描き直していない。\n\n`+
    `Infidelity: figures/infidelity_all_nominal.pdf 全体。公称矩形、全4ノイズ源ON。\n`+
    `χ行列: results/calibration_channel_comparison/post_gate_noise_chi_after_nbar_4p0.pdf のRe χパネル。較正後、nbar=4、post-gate誤差チャネル。χII,II=0.98829300を表示上のみ0としている。全16×16基底を表示。\n`+
    `生成子: figures/nominal_generator_vs_nbar.pdf の(b)パネル。公称矩形、全ノイズON、主要5係数の温度依存。対数縦軸。\n`+
    `駆動波形: figures/bowers_hughes_waveforms_n4.pdf のRectangular列とHughes列。両者に共通する元図の縦軸を左に保存。nbar=4、100 µs、較正後。中央Bowers列はこのスライドでは省略。\n`+
    `パルス整形: figures/pulse_shaping_residual_errors_100us.pdf の(a)パネル。公称矩形・較正矩形・較正Hughes型のInfidelity。光散乱率は一定、較正倍率は温度ごとに異なり、ピーク駆動は方式間で異なる。保存計算点を結ぶ線はガイドで、誤差棒ではない。nbar=4で較正矩形0.9365948252%、整形0.5189950268%。\n`+
    `一部の矩形較正図とパルス比較は別の保存計算に由来する。数値設定の微差があるため、図間で未表示の細かな係数差を同一計算の差と解釈しない。パルス比較の追加収束検証は未完了。\n`+
    `PDFレンダリング: 240 DPI。切り出し範囲と元PDFは .codex-build/results_summary_20261202/pdf_images/manifest.json に記録。`;
  return {slideCount:presentation.slides.items.length,images,removed:remove.length};
}
