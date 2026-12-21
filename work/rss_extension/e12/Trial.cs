using System;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Collections.Generic;
using System.Globalization;
using RAWSimO.Core;
using RAWSimO.Core.Bots;
using RAWSimO.Core.Configurations;
using RAWSimO.Core.Control;
using RAWSimO.Core.Control.Defaults.OrderBatching;
using RAWSimO.Core.Elements;
using RAWSimO.Core.Generator;
using RAWSimO.Core.Items;
using RAWSimO.Core.IO;
using RAWSimO.Core.Management;
using RAWSimO.Core.Randomization;
using RAWSimO.Core.Waypoints;
using static RAWSimO.Core.Control.RepositioningManager;

public class Assignments : BotManager {
    public Assignments(Instance x) : base(x) {}
    protected override void GetNextTask(Bot bot) {
        if(DoParkPodTask(bot)) return;
        var req = Instance.ResourceManager.AvailableAndAssignedExtractRequests
            .Where(r=>Trial.Jobs[r.Item.ID].carrier==bot.ID)
            .OrderBy(r=>r.Item.ID).FirstOrDefault();
        if(req!=null){
            var job=Trial.Jobs[req.Item.ID];
            EnqueueExtract(bot,req.Station,job.pods[job.truth],new List<ExtractRequest>{req});
        } else DoRestTask(bot,PrefRestLocationForBot.Nearest);
    }
    public override void Update(double a,double b){}
    public override void SignalCurrentTime(double t){}
    public override double GetNextEventTime(double t) => double.PositiveInfinity;
}
public class Job {
    public Pod[] pods;
    public int id,carrier,truth,decision,release,due;
    public int dispatch=-1, pickup=-1, service=-1, completed=-1, station=-1;
    public int attempts,firstVisit=-1,arrival=-1,odometer=-1,recovery=-1;
    public int[] Record() => new[]{id,carrier,pods[0].ID,pods[1].ID,truth,decision,release,due,dispatch,pickup,service,completed,station,attempts,firstVisit,arrival,recovery};
}
public class Trial {
    public static Job[] Jobs;
    static int Seed(int seed,string domain){
        var bytes=System.Security.Cryptography.SHA256.HashData(Encoding.UTF8.GetBytes($"E12/{seed}/{domain}"));
        return System.Buffers.Binary.BinaryPrimitives.ReadInt32LittleEndian(bytes) & 0x7fffffff;
    }
    public static bool Stock;
    static int Tick;
    static void Check(bool ok,string what){ if(!ok) throw new Exception(what); }

    public static Waypoint Visit(Bot b, ExtractTask task, Waypoint reserved){
        if(Stock) return reserved;
        Job j=Jobs[task.Requests.Single().Item.ID];
        Check(b.ID==j.carrier && reserved==j.pods[j.truth].Waypoint,"wrong carrier or location");
        if(j.dispatch<0) j.dispatch=Tick;
        j.attempts++;
        // No second transmission on a retry. Correct location after a failed inspection
        // follows by elimination between the only two possible addresses.
        var first=j.pods[j.decision].Waypoint;
        if(first==b.CurrentWaypoint && j.firstVisit<0) { j.firstVisit=Tick; j.odometer=Q(b.StatDistanceTraveled); }
        return first;
    }
    public static void Reached(Bot b){
        if(Stock || !(b.CurrentTask is ExtractTask task) || task.Requests.Count!=1) return;
        Job j=Jobs[task.Requests[0].Item.ID];
        if(j.firstVisit<0 && b.CurrentWaypoint==j.pods[j.decision].Waypoint) { j.firstVisit=Tick; j.odometer=Q(b.StatDistanceTraveled); }
        if(j.arrival<0 && b.CurrentWaypoint==task.OutputStation.Waypoint) j.arrival=Tick;
    }
    static string Manifest(int n,int gap){
        var xml=new StringBuilder("<OrderList Type=\"SimpleItem\"><ItemDescriptions>");
        for(int i=0;i<2*n;i++)xml.Append($"<ItemDescription ID=\"{i}\" Type=\"SimpleItem\" Weight=\"1\"/>");
        xml.Append("</ItemDescriptions><ItemBundles/><Orders>");
        for(int i=0;i<2*n;i++)xml.Append($"<Order TimeStamp=\"{(i/n)*gap}\"><Positions><Position ItemDescriptionID=\"{i}\" Count=\"1\"/></Positions></Order>");
        return xml.Append("</Orders></OrderList>").ToString();
    }
    static int Q(double x) => (int)Math.Round(x*100);
    static int[] Point(Bot b)=>new[]{b.ID,Q(b.X),Q(b.Y),b.Pod==null?-1:b.Pod.ID};
    // Side-looking panel model. All timestamps in the optical log are half-seconds.
    // Visibility uses public geometry only. Both alternatives are always tested.
    static bool Blocks(double x,double y,double dx,double dy,double len2,double radius){
        double u=Math.Clamp((x*dx+y*dy)/len2,0,1);
        return (x-u*dx)*(x-u*dx)+(y-u*dy)*(y-u*dy)<radius*radius;
    }
    static bool View(Bot b,Pod p,Bot[] bots,Pod[] pods,int[] counts) {
        double dx=p.X-b.X,dy=p.Y-b.Y;
        double d2=dx*dx+dy*dy;
        if(d2<.7*.7 || d2>2.5*2.5) return false;
        counts[0]++;
        // Camera boresights at +/-90 degrees. Full FOV 120 degrees per side.
        double lateral=dy*Math.Cos(b.Orientation)-dx*Math.Sin(b.Orientation);
        if(4*lateral*lateral<d2) return false;
        counts[1]++;
        // Four outward tags, ray to center of the nearest face, max incidence 50 degrees.
        bool eastwest=Math.Abs(dx)>=Math.Abs(dy);
        if(eastwest)dx-=Math.Sign(dx)*.45;else dy-=Math.Sign(dy)*.45;
        double ds=dx*dx+dy*dy;
        double cos=Math.Cos(50*Math.PI/180);
        if((eastwest?dx*dx:dy*dy)<cos*cos*ds)return false;
        counts[2]++;
        foreach(var z in pods){
            if(z==p)continue;
            double a=z.X-b.X,c=z.Y-b.Y;
            if(Math.Abs(a)>3 || Math.Abs(c)>3)continue;
            if(Blocks(a,c,dx,dy,ds,.45))return false;
        }
        foreach(var a in bots)
            if(a!=b && Blocks(a.X-b.X,a.Y-b.Y,dx,dy,ds,.35))return false;
        counts[3]++;
        return true;
    }
    // Request: seed, layout, fleet, carrier assignment then decisions. Empty tail = warm-up only.
    static object Shift(int[] cmd){
        int seed=cmd[0],map=cmd[1],n=cmd[2],gap=150,slack=120,end=300;
        bool warm=cmd.Length==3;
        Check(warm || cmd.Length==3+2*n,"command size");
        Stock=false;
        string orderFile=Path.GetFullPath($"orders-{n}-{gap}.xml");
        if(!File.Exists(orderFile)) File.WriteAllText(orderFile,Manifest(n,gap));
        Check(File.ReadAllText(orderFile)==Manifest(n,gap),"order source");
        var layout=new LayoutConfiguration{Seed=Seed(seed,"layout"),BotCount=n,OStationCapacity=n,
             NrHorizontalAisles=8,NrVerticalAisles=6,NPickStationEast=4,NReplenishmentStationWest=4};
        if(map==1) layout.NrHorizontalAisles=10;
        else if(map==2) {
            layout.NrVerticalAisles=8;
            layout.NPickStationWest=4; layout.NPickStationEast=0;
            layout.NReplenishmentStationEast=4; layout.NReplenishmentStationWest=0;
        } else Check(map==0,"unknown map");
        var setting=new SettingConfiguration{Seed=Seed(seed,"engine"),UseAcceleration=true,UseTurnDelay=true,
            QueueHandlingEnabled=true,SimulationDuration=end,LogAction=_=>{}};
        var inv=setting.InventoryConfiguration;
        inv.InitialInventory=0; inv.OrderMode=OrderMode.Fixed;
        inv.FixedInventoryConfiguration=new FixedInventoryConfiguration{OrderFile=orderFile};
        var cc=new ControlConfiguration();
        cc.OrderBatchingConfig=new DefaultOrderBatchingConfiguration{
            OrderSelectionRule=DefaultOrderSelection.FCFS,StationSelectionRule=DefaultOutputStationSelection.LeastBusy};
        cc.PathPlanningConfig.RuntimeLimitPerAgent=60;
        cc.PathPlanningConfig.RunTimeLimitOverall=600;
        var x=InstanceGenerator.GenerateLayout(layout,setting,cc,_=>{});
        x.Randomizer=new RandomizerSimple(setting.Seed);
        var bots=x.Bots.OrderBy(b=>b.ID).ToArray();
        var pairs=new Random(Seed(seed,"pairs"));
        var rng=new Random(Seed(seed,"labels"));
        var pods=x.Pods.OrderBy(p=>p.ID).OrderBy(p=>pairs.Next()).ToArray();
        Check(pods.Length>=4*n && bots.Length==n && x.OrderList.Orders.Count==2*n,"bad dimensions");
        var pos=pods.OrderBy(p=>p.ID).Select(p=>new[]{p.ID,Q(p.X),Q(p.Y)}).ToArray();
        var stations=x.OutputStations.Select(st=>new[]{st.ID,Q(st.X),Q(st.Y)}).ToArray();
        var ledger=new Dictionary<Order,int>();
        Jobs=new Job[2*n];
        for(int i=0;i<2*n;i++){
            var order=x.OrderList.Orders[i];
            var item=order.Positions.Single().Key;
            var j=Jobs[i]=new Job{id=i,carrier=bots[i%n].ID,
                pods=new[]{pods[2*i],pods[2*i+1]},release=(i/n)*gap,due=(i/n)*gap+slack};
            Check(item.ID==i && order.TimeStamp==j.release && j.due<=end,"ledger");
            order.DueTime=j.due;
            ledger[order]=i;
            j.truth=rng.Next(2);
            j.decision=i<n?j.truth:-1; // Warm-up is ordinary fulfillment.
            var stock=j.pods[j.truth]; var pack=x.CreateItemBundle(item,1);
            Check(stock.Add(pack),"stock"); x.NotifyInitialBundleStored(pack,stock);
        }
        int collisions=0;
        x.Collision+=(b,tier)=>{collisions++;};
        x.PodPickup+=(pod,b)=>{
            var j=Jobs.SingleOrDefault(z=>z.pods[z.truth]==pod);
            if(j!=null && j.pickup<0){
                Check(Stock || j.firstVisit>=0,"skipped first visit");
                j.pickup=Tick;
                j.recovery=Q(b.StatDistanceTraveled)-j.odometer;
            }
        };
        x.ItemPicked+=(p,b,st,it)=>{
            var j=Jobs[it.ID];
            Check(j.service<0 && j.pods[j.truth]==p && (Stock || j.carrier==b.ID),"station event mismatch");
            Check(Stock || j.arrival>=0,"skipped station");
            j.service=Tick; j.station=st.ID;
        };
        x.OrderCompleted+=(o,st)=>{
            var j=Jobs[ledger[o]];
            Check(j.service>=0 && j.completed<0 && st.ID==j.station,"completion mismatch");
            j.completed=Tick;
        };
        var frames=new List<int[][]>();
        var visible=new List<int[]>();
        var counts=new int[5];
        var seen=new bool[n,2*n];
        var candidates=Jobs.Skip(n).SelectMany(j=>j.pods).ToArray();
        var history=new List<int[][]>();
        x.StartExecutionTiming();
        for(int half=0;half<=end*2;half++){
            if(half>0) {
                Tick=(half+1)/2;
                if(half==299){
                    if(warm)break;
                    for(int i=0;i<n;i++){
                        var j=Jobs[n+i];Check(j.dispatch==-1,"future dispatch");
                        j.carrier=bots[cmd[3+i]].ID;j.decision=cmd[3+n+i];
                        Check(j.decision==0 || j.decision==1,"bad selection");
                    }
                }
                x.Controller.Update(.5);
            }
            if(half<=298){
                history.Add(bots.Select(b=>new[]{b.ID,Q(b.X),Q(b.Y),Q(b.Orientation),b.Pod==null?-1:b.Pod.ID}).ToArray());
                if(warm && half<=296){
                    for(int k=0;k<n;k++){
                        Bot b=bots[k];
                        for(int c=0;c<candidates.Length;c++){
                            bool now=b.Pod==null && View(b,candidates[c],bots,pods,counts);
                            if(now && seen[k,c]){
                                counts[4]++;
                                visible.Add(new[]{half,k,c/2,c%2});
                            }
                            seen[k,c]=now;
                        }
                    }
                }
                if(half==298)foreach(var p in candidates)
                    Check(Q(p.X)==pos[p.ID][1] && Q(p.Y)==pos[p.ID][2],"moved before release");
            }
            if(half>=300 && half<=500 && half%10==0)frames.Add(bots.Select(Point).ToArray());
        }
        x.StopExecutionTiming();
        Check(x.StatOverallOrdersHandled==Jobs.Count(j=>j.completed>=0),"native totals");
        var digest=Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(JsonSerializer.SerializeToUtf8Bytes(history)));
        return new {seed,n,map,counts,visible,digest,stations,collisions,
                    coords=candidates.Select(p=>pos[p.ID]).ToArray(),
                    distance=Q(bots.Sum(b=>b.StatDistanceTraveled)),jobs=Jobs.Skip(n).Select(j=>j.Record()).ToArray(),frames};
    }
    public static void Main(){
        CultureInfo.CurrentCulture=CultureInfo.InvariantCulture;
        string line;
        while((line=Console.ReadLine())!=null){
            var cmd=JsonSerializer.Deserialize<int[]>(line);
            Console.WriteLine("E12 "+JsonSerializer.Serialize(Shift(cmd)));
        }
    }
}
